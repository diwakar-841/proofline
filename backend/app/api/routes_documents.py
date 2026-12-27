"""Validated, bounded document ingestion endpoints.

Ingestion state / quota notes
------------------------------
A Document row is written with status="processing" *before* any parsing,
chunking, embedding, or SQLite table creation happens, and only flipped to
"completed" once every store (Qdrant, SQLite, Postgres) agrees the upload
succeeded -- or to "failed" (with the partial vectors/table cleaned up) if
any step didn't. This is what makes ingestion state durable across a crash:
a process that dies mid-upload leaves a row stuck at "processing" instead of
leaving orphaned vectors/tables with nothing in Postgres pointing at them --
see scripts/reconcile_ingestion.py, which finds and cleans up exactly that.

Reserving that row is also what closes the tenant quota race: the
count-then-insert used to be two separate, unsynchronized queries, so two
concurrent uploads from the same account could each see a count just under
`max_documents` and both proceed. The reservation (count check + placeholder
insert) now happens inside one transaction serialized by a per-tenant
Postgres advisory lock (see _acquire_tenant_lock), so the second concurrent
request re-checks the count only after the first one's reservation has
already committed. The lock is held only for that quick reservation, not
across the slow parsing/embedding work that follows -- concurrent uploads
from the same tenant still process in parallel once each has reserved its
slot.
"""
import hashlib
import json
import logging
import uuid
import zlib
from pathlib import PurePath

from fastapi import APIRouter, UploadFile, File, Form, Depends, HTTPException
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.core.timeutil import to_utc_iso, utcnow
from app.db.session import SessionLocal, get_db
from app.db.models import Document, User
from app.rag.chunking import ChunkingLimitError, chunk_text, chunk_pdf, chunk_image
from app.rag.model_store import get_model_store
from app.rag.vector_store import get_vector_store
from app.rag.structured_store import get_structured_store
from app.config import settings
from app.api.auth import require_api_key, get_current_user_optional

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/documents", tags=["documents"])
MAX_CAPTION_CHARS = 1000
ALLOWED_TYPES = {"application/pdf", "text/plain", "text/markdown", "text/csv"}
# Ingestion states that reserve a tenant's quota slot -- everything except
# "failed" (a failed attempt's slot is released, see _mark_failed) and rows
# that don't exist at all.
_ACTIVE_STATUSES = ("pending", "processing", "completed")


def _quota_lock_key(owner_id: str | None) -> int:
    """A stable, positive 31-bit int derived from the tenant id, used as
    the key for pg_advisory_xact_lock (see _acquire_tenant_lock). Anonymous
    uploads (owner_id is None, the shared local workspace) all serialize
    against each other under one fixed key rather than each other's
    absence of a key.
    """
    raw = owner_id or "__anonymous_workspace__"
    return zlib.crc32(raw.encode("utf-8")) & 0x7FFFFFFF


def _acquire_tenant_lock(db: Session, owner_id: str | None) -> None:
    """Serialize concurrent uploads from the same tenant for just long
    enough to check-and-reserve a quota slot atomically (see this module's
    docstring). The lock is transaction-scoped (pg_advisory_xact_lock): it
    releases automatically on the next commit/rollback, so it never has to
    be explicitly released and can't be leaked by an exception.

    Postgres-only, matching this project's database_url (see
    app/config.py's docstring -- "PostgreSQL only"). Skipped entirely for
    any other SQLAlchemy dialect (e.g. the in-memory SQLite engine used by
    tests, see tests/test_ingestion_state.py) rather than raising, so non-
    Postgres test/dev setups keep working -- they just lose the atomicity
    guarantee, same as before this change existed.
    """
    if db.bind is not None and db.bind.dialect.name == "postgresql":
        db.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": _quota_lock_key(owner_id)})


def _describe_structured_for_search(filename: str, meta: dict) -> str:
    """A short, human-readable summary of a table -- not its raw rows --
    indexed as a single text chunk so the file stays discoverable through
    normal chat/citation search (e.g. "what data do I have about
    diabetes patients"), even though *answering with numbers* from it
    goes through the structured SQL path instead (see
    agents/structured_query.py)."""
    columns = ", ".join(f"{c['name']} ({c['dtype']})" for c in meta["columns"])
    return (
        f"{filename} is a structured data table with {meta['row_count']} rows "
        f"and the following columns: {columns}. Ask a question about this "
        f"data -- counts, averages, filters, comparisons -- to have it "
        f"queried directly."
    )


@router.post("/upload", dependencies=[Depends(require_api_key)])
async def upload_document(
    file: UploadFile = File(...),
    caption: str | None = Form(None, max_length=MAX_CAPTION_CHARS),
    user: User | None = Depends(get_current_user_optional),
):
    # NULL for an anonymous/no-accounts request (the shared local workspace
    # this project has always had); the requesting account's id once accounts
    # are in use. Every query below is scoped by this value so one account's
    # uploads are never visible to, searchable by, or deletable by another --
    # see app/db/models.py's Document.user_id and
    # app/api/auth.get_current_user_optional.
    owner_id = user.id if user is not None else None
    filename = (PurePath(file.filename or "").name or "unnamed")[: settings.max_upload_filename_chars]
    content_type = file.content_type or ""
    # Do not trust Content-Length; clients can omit it or lie. Read in bounded
    # chunks so a large upload cannot be held in memory before validation.
    content_parts: list[bytes] = []
    total = 0
    while True:
        part = await file.read(1024 * 1024)
        if not part:
            break
        total += len(part)
        if total > settings.max_upload_bytes:
            raise HTTPException(status_code=413, detail=f"file exceeds {settings.max_upload_bytes} bytes")
        content_parts.append(part)
    content = b"".join(content_parts)
    if not content:
        raise HTTPException(status_code=422, detail="empty file")

    # Everything below is blocking work -- PDF parsing, CLIP embedding, SQLite
    # and Qdrant writes, Postgres. It used to run directly inside this `async
    # def`, i.e. ON the event loop, freezing every other request and every open
    # websocket for as long as an upload took to index.
    # The worker must create and close its own SQLAlchemy session. A Session is
    # not thread-safe, and the dependency-created session belongs to the
    # request/dependency thread rather than the worker running parsing and
    # indexing. Passing it across that boundary can corrupt pooled connections
    # or fail with cross-thread errors under concurrent uploads.
    return await run_in_threadpool(_ingest_document, owner_id, filename, content_type, content, caption)


def _discard_partial(document_id: str, structured_meta: dict | None, *, vectors: bool = True) -> None:
    """Best-effort removal of everything an upload wrote before it failed.

    `vectors=False` for failures that happen *before* indexing starts, when
    there is nothing in the vector store to remove.
    """
    if vectors:
        try:
            get_vector_store().delete_document(document_id)
        except Exception:
            logger.exception("could not remove partial vectors for %s", document_id)
    if structured_meta:
        try:
            get_structured_store().drop_table(structured_meta["table"])
        except Exception:
            logger.exception("could not drop partial table %s", structured_meta["table"])


def _ingest_document(
    owner_id: str | None, filename: str, content_type: str, content: bytes, caption: str | None
) -> dict:
    db = SessionLocal()
    try:
        return _ingest_document_with_session(db, owner_id, filename, content_type, content, caption)
    finally:
        db.close()


def _existing_document_response(existing: Document) -> dict:
    response = {
        "document_id": existing.id,
        "filename": existing.filename,
        "modality": existing.modality,
        "chunks_indexed": existing.num_chunks,
        "deduplicated": True,
    }
    if existing.is_structured and existing.schema_json:
        response["row_count"] = existing.row_count
        response["columns"] = [c["name"] for c in json.loads(existing.schema_json)]
    return response


def _find_existing_document(db: Session, content_hash: str, owner_id: str | None) -> Document | None:
    # Deduplication is scoped per-owner (not global): two different
    # accounts uploading the same bytes must each get their own Document
    # row and their own vector-store entries, or the second account would
    # be silently handed back the first account's document_id/citations.
    return (
        db.query(Document)
        .filter(Document.content_hash == content_hash, Document.user_id == owner_id)
        .first()
    )


def _is_searchable(existing: Document) -> bool:
    """Whether a "completed" document's chunks are really in the vector store.

    The relational row and the vector store are two separate stores, and they
    can drift apart (a deleted or replaced index file, a switched database, a
    wiped Qdrant volume). Without this check a re-upload of the same bytes was
    answered "already in your knowledge base" while nothing from the file
    could be retrieved, and the file could never be repaired by uploading it
    again. If the store can't be asked, assume the document is fine rather
    than re-indexing on a transient error.
    """
    try:
        return get_vector_store().has_document(existing.id)
    except Exception:
        logger.warning("could not verify vectors for document %s", existing.id, exc_info=True)
        return True


def _mark_failed(db: Session, doc: Document, exc: BaseException) -> None:
    """Record why an ingestion attempt failed and release its quota slot.

    A failed row is kept (not deleted) so scripts/reconcile_ingestion.py and
    an operator have something to look at, but it's excluded from both the
    quota count (_ACTIVE_STATUSES) and list_documents -- a failed upload
    never counted against a tenant before this durable-state change existed,
    and it shouldn't start now.
    """
    try:
        db.rollback()  # discard any half-applied change from the failed step itself
        doc.status = "failed"
        doc.error_message = f"{type(exc).__name__}: {exc}"[:2000]
        doc.updated_at = utcnow()
        db.add(doc)
        db.commit()
    except Exception:
        logger.exception("could not record failure state for document %s", doc.id)
        db.rollback()


def _ingest_document_with_session(
    db: Session, owner_id: str | None, filename: str, content_type: str, content: bytes, caption: str | None
) -> dict:
    content_hash = hashlib.sha256(content).hexdigest()

    existing = _find_existing_document(db, content_hash, owner_id)
    if existing is not None and existing.status == "completed" and _is_searchable(existing):
        return _existing_document_response(existing)

    # Reserve the quota slot and the durable ingestion-state row atomically
    # (see this module's docstring for why the lock only needs to be held
    # for this short section, not the parsing/embedding work below).
    _acquire_tenant_lock(db, owner_id)
    # Re-check now that we hold the lock: another request for the exact same
    # bytes may have committed a completed row while this one was waiting.
    existing = _find_existing_document(db, content_hash, owner_id)
    if existing is not None and existing.status == "completed" and _is_searchable(existing):
        db.commit()  # releases the advisory lock
        return _existing_document_response(existing)
    if existing is not None and existing.status in ("pending", "processing"):
        # A duplicate upload of the same bytes is already in flight for this
        # tenant. Don't reserve a second slot or index the same content
        # twice -- ask the client to wait rather than silently racing the
        # in-flight attempt.
        db.commit()
        raise HTTPException(status_code=409, detail="this file is already being uploaded, please wait")

    if existing is None:
        active_count = (
            db.query(Document)
            .filter(Document.user_id == owner_id, Document.status.in_(_ACTIVE_STATUSES))
            .count()
        )
        if active_count >= settings.max_documents:
            db.commit()  # releases the advisory lock; nothing to persist
            raise HTTPException(status_code=507, detail="document capacity reached")
        # Generated up front (rather than after parsing, as before) because
        # the structured branch needs a stable id to name its SQLite table
        # before any chunking/embedding happens.
        document_id = str(uuid.uuid4())
        doc = Document(
            id=document_id,
            filename=filename,
            modality="pending",
            content_hash=content_hash,
            size_bytes=len(content),
            user_id=owner_id,
            status="processing",
            attempts=1,
        )
        db.add(doc)
    else:
        # existing.status == "failed": a previous attempt for these exact
        # bytes left its row behind. Reuse it instead of accumulating a new
        # row (and a new quota reservation) for every retry. A "completed"
        # row whose vectors are missing (see _is_searchable) is repaired the
        # same way: re-indexed under its existing id.
        if existing.status == "completed":
            logger.warning("re-indexing %r: its vectors were missing from the vector store", existing.filename)
            if existing.is_structured and existing.table_name:
                try:
                    get_structured_store().drop_table(existing.table_name)
                except Exception:
                    logger.warning("could not drop stale table %s", existing.table_name, exc_info=True)
        document_id = existing.id
        doc = existing
        doc.status = "processing"
        doc.error_message = None
        doc.attempts = (doc.attempts or 0) + 1
        doc.updated_at = utcnow()
    db.commit()  # reserves the slot durably and releases the advisory lock

    structured_meta: dict | None = None

    try:
        if content_type == "application/pdf" or filename.lower().endswith(".pdf"):
            modality, chunks = "pdf", chunk_pdf(content, source=filename, max_pages=settings.max_pdf_pages)
        elif content_type.startswith("image/"):
            modality, chunks = "image", chunk_image(content, source=filename, caption=caption)
        elif content_type == "text/csv" or filename.lower().endswith(".csv"):
            # Tabular data gets a genuinely different technique instead of
            # being read as raw text: parsed into a real table (see
            # rag/structured_store.py) so aggregate/filter questions can be
            # answered by executing SQL over every row. Generic chunking is
            # built for "which passage says X" and has no way to compute
            # "what's the average of this column across N rows" -- no
            # amount of retrieval tuning fixes that; it needs a different
            # tool, not a bigger top_k. See agents/structured_query.py.
            modality = "structured"
            try:
                structured_meta = get_structured_store().register_csv(content, document_id=document_id)
            except Exception as exc:
                raise HTTPException(status_code=422, detail=f"CSV could not be parsed: {exc}") from exc
            description = _describe_structured_for_search(filename, structured_meta)
            chunks = chunk_text(description, source=filename)
        elif content_type in ALLOWED_TYPES or filename.lower().endswith((".txt", ".md")):
            modality, chunks = "text", chunk_text(content.decode("utf-8", errors="ignore"), source=filename)
        else:
            raise HTTPException(status_code=415, detail="unsupported file type")
    except HTTPException as exc:
        _discard_partial(document_id, structured_meta, vectors=False)
        _mark_failed(db, doc, exc)
        raise
    except ChunkingLimitError as exc:
        _discard_partial(document_id, structured_meta, vectors=False)
        _mark_failed(db, doc, exc)
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except Exception as exc:
        _discard_partial(document_id, structured_meta, vectors=False)
        _mark_failed(db, doc, exc)
        logger.warning("could not parse upload %r: %s: %s", filename, type(exc).__name__, exc)
        raise HTTPException(status_code=422, detail=f"file could not be parsed: {type(exc).__name__}") from exc
    if not chunks:
        _discard_partial(document_id, structured_meta, vectors=False)
        exc = HTTPException(status_code=422, detail="file did not contain indexable content")
        _mark_failed(db, doc, exc)
        raise exc

    vector_store = get_vector_store()
    try:
        # `doc.attempts` is this ingestion's attempt number (bumped above
        # for a retried failed upload, set to 1 for a first attempt) --
        # reused as-is as the evidence plane's per-document `version`, so
        # every chunk this call indexes is stamped with "produced by
        # ingestion attempt N of this document_id" (see
        # evidence/registry.py's stamp_vector_payload and
        # rag/vector_store.py's add_chunks).
        num_added = vector_store.add_chunks(chunks, document_id=document_id, version=doc.attempts or 1)
    except Exception as exc:
        # Embedding or vector-store failure: previously escaped as a bare 500 and
        # left the freshly-created SQLite table behind as an orphan.
        logger.exception("indexing %r failed", filename)
        _discard_partial(document_id, structured_meta)
        _mark_failed(db, doc, exc)
        raise HTTPException(status_code=503, detail="document could not be indexed, please try again") from exc

    doc.filename = filename
    doc.modality = modality
    doc.num_chunks = num_added
    doc.is_structured = structured_meta is not None
    doc.table_name = structured_meta["table"] if structured_meta else None
    doc.row_count = structured_meta["row_count"] if structured_meta else None
    doc.schema_json = json.dumps(structured_meta["columns"]) if structured_meta else None
    doc.status = "completed"
    doc.error_message = None
    doc.updated_at = utcnow()
    try:
        db.add(doc)
        db.commit()
    except Exception as exc:
        logger.exception("saving metadata for %r failed", filename)
        db.rollback()
        # Avoid orphaned evidence if the metadata transaction fails.
        _discard_partial(document_id, structured_meta)
        _mark_failed(db, doc, exc)
        raise HTTPException(status_code=503, detail="document metadata could not be saved") from exc

    response = {"document_id": document_id, "filename": filename, "modality": modality, "chunks_indexed": num_added}
    if structured_meta:
        response["row_count"] = structured_meta["row_count"]
        response["columns"] = [c["name"] for c in structured_meta["columns"]]
    return response


@router.get("", dependencies=[Depends(require_api_key)])
def list_documents(db: Session = Depends(get_db), user: User | None = Depends(get_current_user_optional)):
    owner_id = user.id if user is not None else None
    docs = (
        db.query(Document)
        # Only fully-ingested documents are visible: a "processing" row is a
        # durable reservation, not yet real content, and a "failed" row is
        # kept only for scripts/reconcile_ingestion.py's benefit (see this
        # module's docstring) -- neither should appear as if it were a
        # normal, queryable document.
        .filter(Document.user_id == owner_id, Document.status == "completed")
        .order_by(Document.created_at.desc())
        .all()
    )
    return [
        {
            "id": d.id,
            "filename": d.filename,
            "modality": d.modality,
            "num_chunks": d.num_chunks,
            "size_bytes": d.size_bytes,
            "created_at": to_utc_iso(d.created_at),
            "is_structured": d.is_structured,
            "row_count": d.row_count,
        }
        for d in docs
    ]


@router.delete("/{document_id}", dependencies=[Depends(require_api_key)])
def delete_document(
    document_id: str,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user_optional),
):
    owner_id = user.id if user is not None else None
    # Ownership is part of the lookup itself (not a separate check after
    # fetching by id) so a request for another account's document_id gets
    # the same 404 as a nonexistent one -- it never leaks whether that id
    # exists at all.
    doc = db.query(Document).filter(Document.id == document_id, Document.user_id == owner_id).first()
    if doc is None:
        raise HTTPException(status_code=404, detail="document not found")
    get_vector_store().delete_document(document_id)
    if doc.is_structured and doc.table_name:
        get_structured_store().drop_table(doc.table_name)
        get_model_store().invalidate_table(doc.table_name)
    db.query(Document).filter(Document.id == document_id).delete()
    db.commit()
    return {"deleted": document_id}
