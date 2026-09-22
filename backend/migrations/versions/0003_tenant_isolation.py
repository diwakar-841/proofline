"""tenant isolation: user_id on documents and conversations

Closes the gap noted in docs/project_spec.md's "Production boundaries"
section: accounts existed (0002_users_auth) but nothing scoped documents
or conversations to the account that created them, so any two logged-in
users shared one knowledge base and one chat history. See
app/api/routes_documents.py, app/api/routes_chat.py, app/api/websocket.py,
and app/agents/orchestrator.py for the query-side half of this fix.

Both columns are nullable and unindexed-by-default-value NULL rather than
required: NULL means "belongs to the shared/anonymous local workspace",
which keeps a single-user/Termux install that never enables the account
system working exactly as before. Only rows created by an authenticated
request get a real user_id, and only authenticated requests are scoped by
it -- see app/api/auth.py's get_current_user_optional.

Revision ID: 0003_tenant_isolation
Revises: 0002_users_auth
Create Date: 2026-09-17
"""
from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision = "0003_tenant_isolation"
down_revision = "0002_users_auth"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("documents", sa.Column("user_id", sa.String(), nullable=True))
    op.create_index("ix_documents_user_id", "documents", ["user_id"])
    op.create_foreign_key(
        "fk_documents_user_id_users", "documents", "users", ["user_id"], ["id"]
    )

    op.add_column("conversations", sa.Column("user_id", sa.String(), nullable=True))
    op.create_index("ix_conversations_user_id", "conversations", ["user_id"])
    op.create_foreign_key(
        "fk_conversations_user_id_users", "conversations", "users", ["user_id"], ["id"]
    )


def downgrade() -> None:
    op.drop_constraint("fk_conversations_user_id_users", "conversations", type_="foreignkey")
    op.drop_index("ix_conversations_user_id", table_name="conversations")
    op.drop_column("conversations", "user_id")

    op.drop_constraint("fk_documents_user_id_users", "documents", type_="foreignkey")
    op.drop_index("ix_documents_user_id", table_name="documents")
    op.drop_column("documents", "user_id")
