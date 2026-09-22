"""Small time helpers shared by the API layer and the ORM models.

`datetime.utcnow()` is deprecated since Python 3.12 (it emits a
DeprecationWarning and returns a *naive* datetime that is easy to confuse
with local time). The database columns in this project are naive UTC
`DateTime`s, so `utcnow()` below keeps exactly that storage convention
without calling the deprecated API.

`to_utc_iso()` exists because a naive datetime serialised by FastAPI has no
timezone suffix ("2026-09-20T10:38:00"), and browsers parse such a string as
*local* time -- so every timestamp shown by the frontend was shifted by the
viewer's UTC offset. Emitting an explicit "Z" fixes that for every client.
"""
from __future__ import annotations

from datetime import datetime, timezone


def utcnow() -> datetime:
    """Current time as a naive UTC datetime (the storage convention here)."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def to_utc_iso(value: datetime | None) -> str | None:
    """ISO-8601 string with an explicit UTC designator, or None."""
    if value is None:
        return None
    if value.tzinfo is not None:
        value = value.astimezone(timezone.utc).replace(tzinfo=None)
    return value.isoformat() + "Z"
