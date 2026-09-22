"""Blocks server startup until the configured Postgres is reachable.

`alembic upgrade head` (see Dockerfile) fails immediately and loudly the
moment Postgres refuses a connection. That's normal for the first few
seconds of an orchestrated startup (Compose/Kubernetes/most PaaS setups)
where this app's container can come up before the database container is
done accepting connections -- but without a guard, that transient state
produces an infinite crash-restart loop: the process dies, the platform
restarts it, and a multi-frame
`pg8000.exceptions.InterfaceError: Can't create a connection to host ... and
port 5432` traceback piles back into the logs every few seconds for as long
as the race continues. If DATABASE_URL is simply wrong (still pointing at
the local-dev default, or the database was never provisioned), the same
crash-loop runs forever, burying the one fact that actually matters --
"nothing is listening at this host:port" -- under thousands of duplicate
traceback lines.

Run this as a script (see Dockerfile CMD) *before* Alembic so a slow-to-
start database is waited out quietly, and a genuinely unreachable one is
reported exactly once, in one readable line, with a non-zero exit --
instead of letting Alembic's own traceback repeat for as long as the
container keeps getting restarted.
"""
from __future__ import annotations

import logging
import socket
import sys
import time
from urllib.parse import urlsplit

from app.config import settings

logger = logging.getLogger(__name__)

DEFAULT_PG_PORT = 5432


def _target_host_port() -> tuple[str, int]:
    # settings.database_url may be a bare postgresql:// / postgres:// URL or
    # the already-explicit postgresql+pg8000:// form app/db/session.py
    # normalizes to -- urlsplit only looks at the scheme up to the first
    # '+'/':' it doesn't recognize, so both parse to the same host/port here.
    parsed = urlsplit(settings.database_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or DEFAULT_PG_PORT
    return host, port


def wait_for_db(timeout_seconds: float | None = None, interval_seconds: float | None = None) -> None:
    """Poll ``host:port`` with a raw TCP connect until it accepts one.

    Deliberately a bare socket connect rather than a real Postgres handshake
    -- all this needs to know is "is something listening yet", which avoids
    pulling pg8000/SQLAlchemy (and their own error-handling/retry behavior)
    into what is meant to be a simple pre-flight check.
    """
    timeout_seconds = settings.db_wait_timeout_seconds if timeout_seconds is None else timeout_seconds
    interval_seconds = settings.db_wait_interval_seconds if interval_seconds is None else interval_seconds
    host, port = _target_host_port()

    deadline = time.monotonic() + timeout_seconds
    attempt = 0
    while True:
        attempt += 1
        try:
            with socket.create_connection((host, port), timeout=min(interval_seconds, 5)):
                logger.info("Database at %s:%s is accepting connections (attempt %d).", host, port, attempt)
                return
        except OSError as exc:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                logger.error(
                    "Database at %s:%s was not reachable after %.0fs (%d attempts, last error: %s). "
                    "Set DATABASE_URL to a Postgres instance this container can reach, and make sure "
                    "it's running, before starting the app.",
                    host,
                    port,
                    timeout_seconds,
                    attempt,
                    exc,
                )
                raise SystemExit(1) from exc
            logger.warning(
                "Database at %s:%s not reachable yet (attempt %d: %s) -- retrying in %.0fs.",
                host,
                port,
                attempt,
                exc,
                interval_seconds,
            )
            time.sleep(min(interval_seconds, max(remaining, 0)))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
    wait_for_db()
    sys.exit(0)
