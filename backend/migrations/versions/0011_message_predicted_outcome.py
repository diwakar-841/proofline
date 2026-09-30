"""persist predictive-modeling outcome on messages

app/agents/predict_agent.py's PredictAgent.run() computes a structured
`predicted_outcome` dict (target column, predicted value/probability,
per-feature drivers, training-row count, model metric, assumed/unseen
features, answer_source) and it was always sent live over the
REST/websocket "final" payload -- but, unlike claims/groundedness_score/
mode/confidence before it (see 0004/0005/0008/0010), it was never written
to the messages table. A reloaded conversation therefore kept the prose
answer for a past prediction turn but silently lost the structured
breakdown behind it. This adds the missing column -- see
app/db/models.py's Message.predicted_outcome and
app/agents/orchestrator.py's record_assistant_message.

Idempotent (`IF NOT EXISTS`) for the same reason as 0007-0010 --
app/db/session.py's init_db() adds the same column for databases that
were never migrated with Alembic.

Revision ID: 0011_message_predicted_outcome
Revises: 0010_evidence_plane
Create Date: 2026-09-26
"""
from alembic import op

# revision identifiers, used by Alembic.
revision = "0011_message_predicted_outcome"
down_revision = "0010_evidence_plane"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE messages ADD COLUMN IF NOT EXISTS predicted_outcome JSON")


def downgrade() -> None:
    op.execute("ALTER TABLE messages DROP COLUMN IF EXISTS predicted_outcome")
