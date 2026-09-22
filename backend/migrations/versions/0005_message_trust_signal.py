"""persist the groundedness score / verified flag on messages

GraderAgent's groundedness score and the derived verified flag (grounded
and relevant and score >= settings.min_groundedness_score -- see
app/graph/pipeline.py and app/agents/orchestrator.py) were always computed
per turn but, like claims before 0004_message_claims, only ever sent over
the live websocket "final" / REST response -- nothing wrote them to the
messages table, so reloading a conversation lost the trust signal the
self-correction pipeline exists to produce. This adds the two missing
columns -- see app/db/models.py's Message.groundedness_score/Message.verified
and app/agents/orchestrator.py's record_assistant_message.

Revision ID: 0005_message_trust_signal
Revises: 0004_message_claims
Create Date: 2026-09-17
"""
from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision = "0005_message_trust_signal"
down_revision = "0004_message_claims"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("messages", sa.Column("groundedness_score", sa.Float(), nullable=True))
    op.add_column("messages", sa.Column("verified", sa.Boolean(), nullable=True))


def downgrade() -> None:
    op.drop_column("messages", "verified")
    op.drop_column("messages", "groundedness_score")
