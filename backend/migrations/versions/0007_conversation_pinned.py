"""conversations.pinned

Lets a user pin a chat so it is listed first (see routes_chat.py's
PATCH /api/chat/conversations/{id} and list_conversations).

Idempotent (`IF NOT EXISTS`) because app/db/session.py's init_db() adds the
same column for databases that were never migrated with Alembic.

Revision ID: 0007_conversation_pinned
Revises: 0006_message_conversation_index
Create Date: 2026-09-21
"""
from alembic import op

# revision identifiers, used by Alembic.
revision = "0007_conversation_pinned"
down_revision = "0006_message_conversation_index"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE conversations ADD COLUMN IF NOT EXISTS pinned BOOLEAN NOT NULL DEFAULT FALSE")


def downgrade() -> None:
    op.execute("ALTER TABLE conversations DROP COLUMN IF EXISTS pinned")
