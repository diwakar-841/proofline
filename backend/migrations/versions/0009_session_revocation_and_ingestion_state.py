"""users.token_version + documents ingestion state

Two independent, unrelated fixes bundled into one migration because they
were developed together while hardening the app for production:

1. users.token_version -- lets logout / password-reset revoke stateless
   session tokens (see app/core/security.py, app/api/auth.py,
   app/api/routes_auth.py's new POST /api/auth/logout). Existing sessions
   (issued with the implicit version 0) keep working after this migration;
   they're only invalidated the next time that user logs out or resets
   their password.

2. documents.status / error_message / attempts / updated_at -- durable
   ingestion state written *before* chunking/embedding starts, so a crash
   mid-upload leaves a row a reconciliation job can find instead of only
   orphaned Qdrant vectors / SQLite tables (see
   app/api/routes_documents.py and scripts/reconcile_ingestion.py).
   Existing rows predate this column and were, by definition, already
   fully ingested, so they default to "completed".

Idempotent (`IF NOT EXISTS`) for the same reason as migration 0007 --
app/db/session.py's init_db() adds the same columns for databases that
were never migrated with Alembic.

Revision ID: 0009_session_revocation_and_ingestion_state
Revises: 0008_message_mode
Create Date: 2026-09-24
"""
from alembic import op

# revision identifiers, used by Alembic.
revision = "0009_session_revocation_and_ingestion_state"
down_revision = "0008_message_mode"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE users ADD COLUMN IF NOT EXISTS token_version INTEGER NOT NULL DEFAULT 0")
    op.execute("ALTER TABLE documents ADD COLUMN IF NOT EXISTS status VARCHAR NOT NULL DEFAULT 'completed'")
    op.execute("ALTER TABLE documents ADD COLUMN IF NOT EXISTS error_message TEXT")
    op.execute("ALTER TABLE documents ADD COLUMN IF NOT EXISTS attempts INTEGER NOT NULL DEFAULT 0")
    op.execute("ALTER TABLE documents ADD COLUMN IF NOT EXISTS updated_at TIMESTAMP")


def downgrade() -> None:
    op.execute("ALTER TABLE documents DROP COLUMN IF EXISTS updated_at")
    op.execute("ALTER TABLE documents DROP COLUMN IF EXISTS attempts")
    op.execute("ALTER TABLE documents DROP COLUMN IF EXISTS error_message")
    op.execute("ALTER TABLE documents DROP COLUMN IF EXISTS status")
    op.execute("ALTER TABLE users DROP COLUMN IF EXISTS token_version")
