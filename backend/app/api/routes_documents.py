"""Validated, bounded document ingestion endpoints."""
import hashlib
import json
import logging
import uuid
from pathlib import PurePath

from fastapi import APIRouter, UploadFile, File, Form, Depends, HTTPException
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import Session

from app.core.timeutil import to_utc_iso
from app.db.session import get_db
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
    db: Session = Depends(get_db),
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
    return await run_in_threadpool(_ingest_document, db, owner_id, filename, content_type, content, caption)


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
    db: Session, owner_id: str | None, filename: str, content_type: str, content: bytes, caption: str | None
) -> dict:
    content_hash = hashlib.sha256(content).hexdigest()
    # Deduplication is scoped per-owner (not global): two different
    # accounts uploading the same bytes must each get their own Document
    # row and their own vector-store entries, or the second account would
    # be silently handed back the first account's document_id/citations.
    existing = (
        db.query(Document)
        .filter(Document.content_hash == content_hash, Document.user_id == owner_id)
        .first()
    )
    if existing is not None:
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
    if db.query(Document).count() >= settings.max_documents:
        raise HTTPException(status_code=507, detail="document capacity reached")

    # Generated up front (rather than after parsing, as before) because the
    # structured branch needs a stable id to name its SQLite table before
    # any chunking/embedding happens.
    document_id = str(uuid.uuid4())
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
    except HTTPException:
        _discard_partial(document_id, structured_meta, vectors=False)
        raise
    except ChunkingLimitError as exc:
        _discard_partial(document_id, structured_meta, vectors=False)
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except Exception as exc:
        _discard_partial(document_id, structured_meta, vectors=False)
        logger.warning("could not parse upload %r: %s: %s", filename, type(exc).__name__, exc)
        raise HTTPException(status_code=422, detail=f"file could not be parsed: {type(exc).__name__}") from exc
    if not chunks:
        _discard_partial(document_id, structured_meta, vectors=False)
        raise HTTPException(status_code=422, detail="file did not contain indexable content")

    vector_store = get_vector_store()
    try:
        num_added = vector_store.add_chunks(chunks, document_id=document_id)
    except Exception as exc:
        # Embedding or vector-store failure: previously escaped as a bare 500 and
        # left the freshly-created SQLite table behind as an orphan.
        logger.exception("indexing %r failed", filename)
        _discard_partial(document_id, structured_meta)
        raise HTTPException(status_code=503, detail="document could not be indexed, please try again") from exc

    doc = Document(
        id=document_id,
        filename=filename,
        modality=modality,
        num_chunks=num_added,
        content_hash=content_hash,
        size_bytes=len(content),
        is_structured=structured_meta is not None,
        table_name=structured_meta["table"] if structured_meta else None,
        row_count=structured_meta["row_count"] if structured_meta else None,
        schema_json=json.dumps(structured_meta["columns"]) if structured_meta else None,
        user_id=owner_id,
    )
    try:
        db.add(doc)
        db.commit()
    except Exception as exc:
        logger.exception("saving metadata for %r failed", filename)
        db.rollback()
        # Avoid orphaned evidence if the metadata transaction fails.
        _discard_partial(document_id, structured_meta)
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
        .filter(Document.user_id == owner_id)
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
