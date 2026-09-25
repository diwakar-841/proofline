"""Finds and repairs the cross-store inconsistencies documented on
app/api/routes_documents.py: a Document row (Postgres) stuck in
"processing" because the worker that owned it crashed, and Qdrant vectors /
SQLite tables that were written but have no (or no longer any) Postgres row
pointing at them -- the two failure shapes a crash between stores can leave
behind, since ingestion writes to Postgres, Qdrant, and SQLite are not
committed atomically.

Two independent checks:

1. Stuck rows: any Document with status in ("pending", "processing") whose
   updated_at is older than --stuck-after-seconds (default:
   settings.ingestion_reconcile_stuck_after_seconds) almost certainly
   belongs to a worker that died mid-upload -- a healthy upload finishes in
   seconds, not the tens of minutes this defaults to. Its partial vectors/
   table are deleted the same way a live failure does
   (routes_documents._discard_partial), and the row is marked "failed" so
   it's excluded from quota counts and list_documents, exactly like an
   upload that failed in real time.

2. True orphans: document_ids present in the vector store, or `doc_*`
   tables present in the structured store, with no matching Document row
   at all (any status). These can only be produced by a crash between one
   store's write committing and the Document row itself being written (or
   by the Document row being hard-deleted through some path other than
   DELETE /api/documents/{id}, which already cleans up both stores itself).
   They're deleted outright -- there's no row to reconcile them against.

Run as a script, ideally on a schedule (cron / a periodic job in whatever
orchestrates this deployment) rather than only reactively after an
incident:

    python -m scripts.reconcile_ingestion
    python -m scripts.reconcile_ingestion --dry-run
    python -m scripts.reconcile_ingestion --stuck-after-seconds 300

--dry-run reports what it would do without changing anything -- use it
first against a production database before trusting the default flags.
"""
from __future__ import annotations

import argparse
import logging
from datetime import timedelta

from app.config import settings
from app.core.timeutil import utcnow
from app.db.models import Document
from app.db.session import SessionLocal
from app.rag.structured_store import get_structured_store
from app.rag.vector_store import get_vector_store

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("reconcile_ingestion")


def reconcile_stuck_rows(stuck_after_seconds: int, *, dry_run: bool) -> int:
    db = SessionLocal()
    fixed = 0
    try:
        cutoff = utcnow() - timedelta(seconds=stuck_after_seconds)
        stuck = (
            db.query(Document)
            .filter(Document.status.in_(("pending", "processing")))
            .filter((Document.updated_at.is_(None)) | (Document.updated_at < cutoff))
            .all()
        )
        for doc in stuck:
            logger.info(
                "stuck ingestion: document_id=%s filename=%r status=%s updated_at=%s",
                doc.id, doc.filename, doc.status, doc.updated_at,
            )
            if dry_run:
                fixed += 1
                continue
            try:
                get_vector_store().delete_document(doc.id)
            except Exception:
                logger.exception("could not remove vectors for stuck document %s", doc.id)
            if doc.table_name:
                try:
                    get_structured_store().drop_table(doc.table_name)
                except Exception:
                    logger.exception("could not drop table %s for stuck document %s", doc.table_name, doc.id)
            doc.status = "failed"
            doc.error_message = "reconciled: ingestion worker did not complete (stuck in %s)" % doc.status
            doc.updated_at = utcnow()
            db.add(doc)
            db.commit()
            fixed += 1
    finally:
        db.close()
    return fixed


def reconcile_orphans(*, dry_run: bool) -> int:
    db = SessionLocal()
    removed = 0
    try:
        known_ids = {row[0] for row in db.query(Document.id).all()}
        known_tables = {row[0] for row in db.query(Document.table_name).filter(Document.table_name.isnot(None)).all()}

        vector_store = get_vector_store()
        for document_id in vector_store.list_document_ids():
            if document_id in known_ids:
                continue
            logger.info("orphaned vectors: document_id=%s (no matching Document row)", document_id)
            removed += 1
            if not dry_run:
                try:
                    vector_store.delete_document(document_id)
                except Exception:
                    logger.exception("could not remove orphaned vectors for %s", document_id)

        structured_store = get_structured_store()
        for table in structured_store.list_tables():
            if table in known_tables:
                continue
            logger.info("orphaned table: %s (no matching Document row)", table)
            removed += 1
            if not dry_run:
                try:
                    structured_store.drop_table(table)
                except Exception:
                    logger.exception("could not drop orphaned table %s", table)
    finally:
        db.close()
    return removed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--stuck-after-seconds",
        type=int,
        default=settings.ingestion_reconcile_stuck_after_seconds,
        help="Treat a pending/processing row older than this as abandoned (default: from settings).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Report what would change without changing it.")
    parser.add_argument("--skip-orphans", action="store_true", help="Skip the vector-store/table orphan scan.")
    args = parser.parse_args()

    stuck_fixed = reconcile_stuck_rows(args.stuck_after_seconds, dry_run=args.dry_run)
    orphans_removed = 0 if args.skip_orphans else reconcile_orphans(dry_run=args.dry_run)

    verb = "would fix" if args.dry_run else "fixed"
    logger.info("%s %d stuck row(s), %d orphan(s)", verb, stuck_fixed, orphans_removed)


if __name__ == "__main__":
    main()
