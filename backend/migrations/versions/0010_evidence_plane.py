"""persist calibrated confidence + arbitration on messages

The versioned evidence plane (see app/evidence/registry.py's docstring)
adds a stable evidence_id/version to every retrievable chunk, structured
SQL result, and predictive-model passage, threaded through citations and
claims. Alongside it, app/agents/arbiter.py runs an independent-provider
disagreement check plus a cross-claim contradiction check, and
app/evaluation/confidence.py combines that with retrieval quality, source
freshness, and (for the predictive path) model-fit quality into a single
calibrated confidence figure -- see app/graph/pipeline.py's
grade_answer_node/run_hybrid and app/agents/predict_agent.py/
structured_query.py for where each route computes it.

Both were, like groundedness_score/claims before them (see
0004_message_claims and 0005_message_trust_signal), always computed and
sent live over the websocket/REST "final" payload but never written to
the messages table -- so a reloaded conversation lost them. This adds the
three missing columns -- see app/db/models.py's Message.confidence /
Message.confidence_breakdown / Message.arbitration and
app/agents/orchestrator.py's record_assistant_message.

Idempotent (`IF NOT EXISTS`) for the same reason as 0007/0008/0009 --
app/db/session.py's init_db() adds the same columns for databases that
were never migrated with Alembic.

Revision ID: 0010_evidence_plane
Revises: 0009_session_revocation_and_ingestion_state
Create Date: 2026-09-25
"""
from alembic import op

# revision identifiers, used by Alembic.
revision = "0010_evidence_plane"
down_revision = "0009_session_revocation_and_ingestion_state"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE messages ADD COLUMN IF NOT EXISTS confidence DOUBLE PRECISION")
    op.execute("ALTER TABLE messages ADD COLUMN IF NOT EXISTS confidence_breakdown JSON")
    op.execute("ALTER TABLE messages ADD COLUMN IF NOT EXISTS arbitration JSON")


def downgrade() -> None:
    op.execute("ALTER TABLE messages DROP COLUMN IF EXISTS arbitration")
    op.execute("ALTER TABLE messages DROP COLUMN IF EXISTS confidence_breakdown")
    op.execute("ALTER TABLE messages DROP COLUMN IF EXISTS confidence")
