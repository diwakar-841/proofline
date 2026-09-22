"""Tests for StructuredStore's read-only enforcement (app/rag/structured_store.py).

The SQL executed here is model-generated (see agents/structured_query.py),
so these tests exist to prove two things independently:

1. `_validate_select` rejects the obvious cases with a clear message (used
   to drive the SQL-repair retry loop).
2. `_authorizer` -- the real enforcement boundary, installed on the
   connection only for the duration of `run_select` -- still blocks a
   mutating/schema/pragma statement even in scenarios a text-based check
   could plausibly miss, and never leaks into blocking the store's own
   legitimate writes (register_csv/drop_table) afterwards.

Uses a real on-disk-free SQLite connection (":memory:" via a temp path) --
no mocking needed since sqlite3 is stdlib and fast.
"""
import pytest

from app.rag.structured_store import StructuredStore, _validate_select


@pytest.fixture
def store(tmp_path, monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, "structured_db_path", str(tmp_path / "structured-test.sqlite3"))
    return StructuredStore()


def _load_sample(store: StructuredStore) -> dict:
    csv_bytes = b"name,age\nAlice,30\nBob,25\nCarol,40\n"
    return store.register_csv(csv_bytes, document_id="11111111-1111-1111-1111-111111111111")


# --- _validate_select: fast textual pre-check ---


@pytest.mark.parametrize(
    "sql",
    [
        "",
        "   ",
        "DROP TABLE doc_1",
        "INSERT INTO doc_1 VALUES (1)",
        "SELECT * FROM doc_1; DROP TABLE doc_1",
        "PRAGMA table_info(doc_1)",
        "ATTACH DATABASE 'x.db' AS x",
    ],
)
def test_validate_select_rejects_non_select(sql):
    with pytest.raises(ValueError):
        _validate_select(sql)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM doc_1",
        "  select count(*) from doc_1",
        "WITH t AS (SELECT * FROM doc_1) SELECT * FROM t",
    ],
)
def test_validate_select_allows_plain_select(sql):
    _validate_select(sql)  # must not raise


# --- run_select: end-to-end against a real table ---


def test_run_select_returns_rows_for_a_plain_query(store):
    meta = _load_sample(store)
    columns, rows = store.run_select(f'SELECT name FROM "{meta["table"]}" ORDER BY age', row_limit=10)
    assert columns == ["name"]
    assert rows == [("Bob",), ("Alice",), ("Carol",)]


def test_run_select_allows_aggregates_and_ctes(store):
    meta = _load_sample(store)
    columns, rows = store.run_select(
        f'WITH t AS (SELECT * FROM "{meta["table"]}") SELECT COUNT(*), AVG(age) FROM t', row_limit=10
    )
    assert columns == ["COUNT(*)", "AVG(age)"]
    assert rows == [(3, 95 / 3)]


def test_run_select_rejects_write_via_validate_select(store):
    meta = _load_sample(store)
    with pytest.raises(ValueError):
        store.run_select(f'DELETE FROM "{meta["table"]}"', row_limit=10)


def test_run_select_authorizer_blocks_what_the_regex_pre_check_does_not_anticipate(store):
    """`_validate_select`'s keyword list can't enumerate every dangerous
    surface (e.g. it has no entry for `load_extension`). The authorizer is
    the backstop: it denies by resolved operation, not by keyword, so a
    query the pre-check would have let through is still stopped before any
    row is touched.
    """
    meta = _load_sample(store)
    sql = f'SELECT load_extension(\'whatever\') FROM "{meta["table"]}"'
    _validate_select(sql)  # the textual pre-check has no opinion on this -- passes
    with pytest.raises(Exception):
        store.run_select(sql, row_limit=10)


def test_authorizer_is_removed_after_run_select_so_writes_still_work(store):
    """The connection is shared with register_csv/drop_table, which must
    keep working normally after a run_select call -- the authorizer must
    not stay installed and start blocking the store's own writes."""
    meta = _load_sample(store)
    store.run_select(f'SELECT * FROM "{meta["table"]}"', row_limit=10)
    # drop_table performs a real DROP TABLE on the same connection; if the
    # read-only authorizer leaked past run_select, this would raise.
    store.drop_table(meta["table"])
    assert store.schema_for(meta["table"]) is None


def test_authorizer_is_removed_even_when_run_select_raises(store):
    """The authorizer must be uninstalled in a `finally`, not only on the
    success path, or a rejected query would permanently wedge the
    connection into read-only mode for every later legitimate write."""
    meta = _load_sample(store)
    with pytest.raises(Exception):
        store.run_select(f'SELECT load_extension(\'x\') FROM "{meta["table"]}"', row_limit=10)
    # A second, unrelated document's CSV registration must still work.
    second = store.register_csv(b"x\n1\n2\n", document_id="22222222-2222-2222-2222-222222222222")
    assert second["row_count"] == 2
