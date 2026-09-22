"""index messages.conversation_id

Every conversation-history read (GET /api/chat/conversations/{id}/messages and
the per-conversation summaries on GET /api/chat/conversations) filters
`messages` by conversation_id. Without an index that is a sequential scan of the
whole table, which gets slower with every message ever stored.

Idempotent (`IF NOT EXISTS`) because app/db/session.py's init_db() creates the
same index for databases that were never migrated with Alembic.

Revision ID: 0006_message_conversation_index
Revises: 0005_message_trust_signal
Create Date: 2026-09-20
"""
from alembic import op

# revision identifiers, used by Alembic.
revision = "0006_message_conversation_index"
down_revision = "0005_message_trust_signal"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE INDEX IF NOT EXISTS ix_messages_conversation_id ON messages (conversation_id)")


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ix_messages_conversation_id")
