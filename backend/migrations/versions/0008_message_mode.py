"""persist the chat mode on messages

Which chat mode answered a turn ("knowledge_base" / "general" / "hybrid" --
see app/agents/orchestrator.py's CHAT_MODES) was always computed and sent
live over the websocket/REST "final" payload, but -- like claims before
0004_message_claims and the trust signal before 0005_message_trust_signal --
nothing wrote it to the messages table. A reloaded conversation lost the
value, so ChatWindow.tsx's mode badge ("General" / "Hybrid") rendered
correctly for a turn that just streamed in and then silently vanished the
moment that same turn was read back from history. This adds the missing
column -- see app/db/models.py's Message.mode and
app/agents/orchestrator.py's record_assistant_message.

Idempotent (`IF NOT EXISTS`) for the same reason as
0007_conversation_pinned: app/db/session.py's init_db() adds the same
column for databases that were never migrated with Alembic.

Revision ID: 0008_message_mode
Revises: 0007_conversation_pinned
Create Date: 2026-09-23
"""
from alembic import op

# revision identifiers, used by Alembic.
revision = "0008_message_mode"
down_revision = "0007_conversation_pinned"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE messages ADD COLUMN IF NOT EXISTS mode VARCHAR")


def downgrade() -> None:
    op.execute("ALTER TABLE messages DROP COLUMN IF EXISTS mode")
