from datetime import datetime, timedelta, timezone

from app.core.timeutil import to_utc_iso, utcnow


def test_utcnow_is_naive_and_close_to_the_real_utc_time():
    now = utcnow()
    assert now.tzinfo is None
    assert abs((datetime.now(timezone.utc).replace(tzinfo=None) - now).total_seconds()) < 5


def test_naive_datetimes_are_serialised_with_an_explicit_utc_designator():
    # Without the "Z" a browser parses the string as *local* time and every
    # timestamp is shifted by the viewer's UTC offset.
    assert to_utc_iso(datetime(2026, 9, 20, 10, 38, 0)) == "2026-09-20T10:38:00Z"


def test_aware_datetimes_are_converted_to_utc():
    ist = timezone(timedelta(hours=5, minutes=30))
    assert to_utc_iso(datetime(2026, 9, 20, 16, 8, 0, tzinfo=ist)) == "2026-09-20T10:38:00Z"


def test_none_stays_none():
    assert to_utc_iso(None) is None
