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

CRASH FIX (2026-09-25): this revision id is 43 characters long, but
Alembic's default `alembic_version.version_num` column is
`VARCHAR(32)` (see migration 0006 at 31 chars -- already close to the
limit). Every deploy was crash-looping because the final bookkeeping
`UPDATE alembic_version SET version_num='0009_session_revocation_and_
ingestion_state' ...` was rejected by Postgres with `value too long
for type character varying(32)` (SQLSTATE 22001), so this migration
never committed and the container never started.

Fix: widen that column as the *first* statement below, inside this
migration's own transaction, before Alembic's internal version-stamp
UPDATE runs at the end of it. This both unblocks this deploy and
future-proofs the project against any later descriptive revision id
longer than 32 chars (rather than only patching this one id).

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
    # Must run first: widens the column Alembic itself writes the revision
    # id into, so the UPDATE alembic_version ... that Alembic issues after
    # this function returns no longer overflows VARCHAR(32). 255 gives
    # generous headroom for future descriptive revision ids.
    op.execute("ALTER TABLE alembic_version ALTER COLUMN version_num TYPE VARCHAR(255)")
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
