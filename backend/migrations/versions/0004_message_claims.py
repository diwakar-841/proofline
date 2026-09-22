"""persist per-claim verification detail on messages

Claim-level output from GraderAgent.grade_answer (claim text, whether it's
supported, and its citation_indices -- see app/agents/grader.py) was always
computed but only ever sent over the live websocket "final" event; nothing
wrote it to the messages table, so reloading a conversation lost it even
though citations and the correction trace both survived a reload. This adds
the missing column -- see app/db/models.py's Message.claims and
app/agents/orchestrator.py's record_assistant_message.

Revision ID: 0004_message_claims
Revises: 0003_tenant_isolation
Create Date: 2026-09-17
"""
from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision = "0004_message_claims"
down_revision = "0003_tenant_isolation"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "messages",
        sa.Column("claims", sa.JSON(), nullable=True, server_default=sa.text("'[]'::json")),
    )


def downgrade() -> None:
    op.drop_column("messages", "claims")
