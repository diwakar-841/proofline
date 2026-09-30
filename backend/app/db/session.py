"""SQLAlchemy engine/session setup for PostgreSQL.

Import `get_db` as a FastAPI dependency. The Termux configuration uses the
pure-Python pg8000 PostgreSQL driver.
"""
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import sessionmaker, declarative_base

from app.config import settings

database_url = settings.database_url
# SQLAlchemy maps a bare postgresql:// URL to the psycopg2 driver. This
# project uses pg8000 instead because it installs cleanly on Termux, so make
# the driver explicit even when an older .env still has the generic URL.
if database_url.startswith("postgresql://"):
    database_url = database_url.replace("postgresql://", "postgresql+pg8000://", 1)
elif database_url.startswith("postgres://"):
    database_url = database_url.replace("postgres://", "postgresql+pg8000://", 1)

# pool_recycle: managed Postgres / proxies drop idle connections; recycling avoids
# handing out a connection the server already closed.
engine = create_engine(database_url, pool_pre_ping=True, pool_recycle=1800)
SessionLocal = sessionmaker(autoflush=False, bind=engine)
Base = declarative_base()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    """Create tables if they don't exist. Called once on app startup.

    This remains a zero-friction fallback for local/dev installs (including
    a single-user Termux install) and databases that predate Alembic being
    introduced to this project -- it's idempotent against both a fresh
    database and one already fully migrated by Alembic (create_all no-ops
    on existing tables, and the column checks below no-op once the columns
    exist). For any real deployment, prefer running `alembic upgrade head`
    as an explicit step before starting the app (see backend/migrations/ and
    the README) -- it gives you a reviewable, reversible history of schema
    changes instead of ad-hoc ALTER TABLE calls baked into startup code.
    """
    from app.db import models  # noqa: F401  (register models on Base)
    Base.metadata.create_all(bind=engine)
    # The project originally shipped without document hashes/sizes, added
    # here as a startup patch before Alembic existed in this project. New
    # columns should be added as an Alembic migration instead (see
    # backend/migrations/versions/) -- this block stays only so a database
    # that was created before Alembic existed still upgrades cleanly.
    # Read every table's columns up front with ONE inspector, before the DDL
    # transaction below opens -- previously new inspectors (and therefore new
    # pooled connections) were created from inside the open transaction.
    inspector = inspect(engine)
    columns = {column["name"] for column in inspector.get_columns("documents")}
    conversation_columns = {column["name"] for column in inspector.get_columns("conversations")}
    message_columns = {column["name"] for column in inspector.get_columns("messages")}
    user_columns = {column["name"] for column in inspector.get_columns("users")}
    with engine.begin() as connection:
        if "content_hash" not in columns:
            connection.execute(text("ALTER TABLE documents ADD COLUMN content_hash VARCHAR(64) NOT NULL DEFAULT ''"))
        if "size_bytes" not in columns:
            connection.execute(text("ALTER TABLE documents ADD COLUMN size_bytes INTEGER DEFAULT 0"))
        # Added for structured (tabular) document support -- see
        # rag/structured_store.py. Same "startup patch, not a real
        # migration" caveat as the two columns above.
        if "is_structured" not in columns:
            connection.execute(text("ALTER TABLE documents ADD COLUMN is_structured BOOLEAN NOT NULL DEFAULT FALSE"))
        if "table_name" not in columns:
            connection.execute(text("ALTER TABLE documents ADD COLUMN table_name VARCHAR"))
        if "row_count" not in columns:
            connection.execute(text("ALTER TABLE documents ADD COLUMN row_count INTEGER"))
        if "schema_json" not in columns:
            connection.execute(text("ALTER TABLE documents ADD COLUMN schema_json TEXT"))
        # Tenant isolation (see migrations/versions/0003_tenant_isolation.py
        # for the real migration and app/api/routes_documents.py /
        # routes_chat.py for how this column is used). NULL means "shared
        # local workspace", so this patch is safe to apply even to a
        # database with existing rows.
        if "user_id" not in columns:
            connection.execute(text("ALTER TABLE documents ADD COLUMN user_id VARCHAR"))
        if "pinned" not in conversation_columns:
            connection.execute(text("ALTER TABLE conversations ADD COLUMN pinned BOOLEAN NOT NULL DEFAULT FALSE"))
        if "user_id" not in conversation_columns:
            connection.execute(text("ALTER TABLE conversations ADD COLUMN user_id VARCHAR"))
        if "claims" not in message_columns:
            connection.execute(text("ALTER TABLE messages ADD COLUMN claims JSON"))
        # Per-turn verification result, computed by the grader every turn
        # but -- like `claims` above -- not persisted until now, so a page
        # reload lost it. Nullable so existing rows just render as
        # "no verification detail available" rather than erroring.
        if "groundedness_score" not in message_columns:
            connection.execute(text("ALTER TABLE messages ADD COLUMN groundedness_score DOUBLE PRECISION"))
        if "verified" not in message_columns:
            connection.execute(text("ALTER TABLE messages ADD COLUMN verified BOOLEAN"))
        # Which chat mode answered the turn -- like `claims` and
        # `groundedness_score` above, computed every turn but never
        # persisted, so the mode badge disappeared on every reload. See
        # app/db/models.py's Message.mode and
        # app/agents/orchestrator.py's record_assistant_message.
        if "mode" not in message_columns:
            connection.execute(text("ALTER TABLE messages ADD COLUMN mode VARCHAR"))
        # Evidence plane: calibrated confidence + independent-verifier
        # arbitration (see migrations/versions/0010_evidence_plane.py,
        # app/evaluation/confidence.py and app/agents/arbiter.py). Same
        # "computed every turn but never persisted" gap as the columns
        # above -- nullable so pre-existing rows just render with no
        # confidence detail.
        if "confidence" not in message_columns:
            connection.execute(text("ALTER TABLE messages ADD COLUMN confidence DOUBLE PRECISION"))
        if "confidence_breakdown" not in message_columns:
            connection.execute(text("ALTER TABLE messages ADD COLUMN confidence_breakdown JSON"))
        if "arbitration" not in message_columns:
            connection.execute(text("ALTER TABLE messages ADD COLUMN arbitration JSON"))
        # Predictive-modeling verdict (see
        # migrations/versions/0011_message_predicted_outcome.py and
        # app/agents/predict_agent.py). Same "computed every turn but never
        # persisted" gap as the columns above -- nullable so pre-existing
        # rows, and every non-predictive turn, just have nothing here.
        if "predicted_outcome" not in message_columns:
            connection.execute(text("ALTER TABLE messages ADD COLUMN predicted_outcome JSON"))
        # Same index as migrations/versions/0006_message_conversation_index.py --
        # `create_all` never adds an index to a table that already exists.
        connection.execute(text("CREATE INDEX IF NOT EXISTS ix_messages_conversation_id ON messages (conversation_id)"))
        # Session revocation (see app/db/models.py's User.token_version and
        # migrations/versions/0009_session_revocation_and_ingestion_state.py).
        if "token_version" not in user_columns:
            connection.execute(text("ALTER TABLE users ADD COLUMN token_version INTEGER NOT NULL DEFAULT 0"))
        # Durable ingestion state (see app/db/models.py's Document.status and
        # app/api/routes_documents.py). Existing rows predate this column and
        # were, by definition, already fully ingested -- default them to
        # "completed" rather than leaving them stuck out of list_documents.
        if "status" not in columns:
            connection.execute(text("ALTER TABLE documents ADD COLUMN status VARCHAR NOT NULL DEFAULT 'completed'"))
        if "error_message" not in columns:
            connection.execute(text("ALTER TABLE documents ADD COLUMN error_message TEXT"))
        if "attempts" not in columns:
            connection.execute(text("ALTER TABLE documents ADD COLUMN attempts INTEGER NOT NULL DEFAULT 0"))
        if "updated_at" not in columns:
            connection.execute(text("ALTER TABLE documents ADD COLUMN updated_at TIMESTAMP"))
