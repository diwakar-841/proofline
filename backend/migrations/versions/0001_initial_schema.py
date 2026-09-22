"""initial schema: documents, conversations, messages

Matches app/db/models.py as it stands today -- including content_hash,
size_bytes, is_structured, table_name, row_count, and schema_json on
`documents`, which app/db/session.py's init_db() previously had to patch
onto pre-Alembic databases with ad-hoc ALTER TABLE calls (see that
function's docstring). A database that already has those columns via that
startup-patch path is already caught up: run `alembic stamp head` there
instead of `alembic upgrade head` (see README.md's "Database migrations"
section) so this revision isn't replayed against tables that already
exist.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-09-16
"""
from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision = "0001_initial_schema"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "documents",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("filename", sa.String(), nullable=False),
        sa.Column("modality", sa.String(), nullable=False),
        sa.Column("num_chunks", sa.Integer(), server_default="0"),
        sa.Column("content_hash", sa.String(length=64), nullable=False, server_default=""),
        sa.Column("size_bytes", sa.Integer(), server_default="0"),
        sa.Column("created_at", sa.DateTime(), nullable=True),
        sa.Column("is_structured", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("table_name", sa.String(), nullable=True),
        sa.Column("row_count", sa.Integer(), nullable=True),
        sa.Column("schema_json", sa.Text(), nullable=True),
    )
    op.create_index("ix_documents_content_hash", "documents", ["content_hash"])

    op.create_table(
        "conversations",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("title", sa.String(), server_default="New conversation"),
        sa.Column("created_at", sa.DateTime(), nullable=True),
    )

    op.create_table(
        "messages",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column(
            "conversation_id",
            sa.String(),
            sa.ForeignKey("conversations.id"),
            nullable=True,
        ),
        sa.Column("role", sa.String(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("citations", sa.JSON(), nullable=True),
        sa.Column("correction_trace", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=True),
    )


def downgrade() -> None:
    op.drop_table("messages")
    op.drop_table("conversations")
    op.drop_index("ix_documents_content_hash", table_name="documents")
    op.drop_table("documents")
