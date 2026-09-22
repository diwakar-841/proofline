"""Alembic environment.

Deliberately reuses the app's own SQLAlchemy engine (app/db/session.py)
instead of re-deriving a connection string here. That engine already:

- resolves DATABASE_URL from app/config.py (.env / environment), and
- normalizes a bare postgresql:// or postgres:// URL to the pg8000 driver
  this project builds against (see session.py's comment on why -- pg8000
  installs cleanly on Termux, unlike psycopg2).

Keeping that logic in exactly one place means migrations always target
whatever database the running app itself would connect to, with no
separate "migrations database URL" to keep in sync by hand.
"""
from __future__ import annotations

from logging.config import fileConfig

from alembic import context

from app.db.session import Base, engine
from app.db import models  # noqa: F401  registers tables on Base.metadata

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def run_migrations_offline() -> None:
    """Emit SQL to stdout without a live DB connection.

    Used by `alembic upgrade head --sql`, e.g. to hand a DBA a reviewable
    script instead of letting this process touch production directly.
    """
    context.configure(
        url=str(engine.url),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    with engine.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
