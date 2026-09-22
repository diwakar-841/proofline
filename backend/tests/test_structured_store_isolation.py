"""Security + robustness tests for StructuredStore.run_select and CSV ingestion.

Every account's CSVs live in ONE shared SQLite file, and the SQL that reads them
is written by an LLM from an untrusted question. These tests pin the guarantees
that keep one tenant from reading another's tables, and keep one runaway query
from freezing the store for everybody.
"""
import pytest

from app.rag.structured_store import StructuredStore, _validate_select


@pytest.fixture
def store(tmp_path, monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, "structured_db_path", str(tmp_path / "isolation.sqlite3"))
    return StructuredStore()


@pytest.fixture
def two_tenants(store):
    a = store.register_csv(b"name,age\nAlice,30\nBob,25\n", document_id="aaaa-1111")
    b = store.register_csv(b"secret\ntenant-b-private-value\n", document_id="bbbb-2222")
    return a["table"], b["table"]


def _rows(store, sql, allowed):
    return store.run_select(sql, row_limit=50, allowed_tables=allowed)[1]


# --- cross-tenant isolation ---


def test_own_table_is_readable(store, two_tenants):
    own, _ = two_tenants
    assert _rows(store, f'SELECT name FROM "{own}" ORDER BY name', [own]) == [("Alice",), ("Bob",)]


def test_own_table_count_and_cte_still_work(store, two_tenants):
    own, _ = two_tenants
    assert _rows(store, f'SELECT count(*) FROM "{own}"', [own]) == [(2,)]
    assert _rows(store, f'WITH t AS (SELECT * FROM "{own}") SELECT count(*) FROM t', [own]) == [(2,)]


@pytest.mark.parametrize(
    "template",
    [
        'SELECT * FROM "{other}"',
        'WITH t AS (SELECT * FROM "{other}") SELECT * FROM t',
        'SELECT (SELECT secret FROM "{other}")',
        'SELECT a.name FROM "{own}" a JOIN "{other}" b ON 1=1',
    ],
)
def test_another_tenants_table_cannot_be_read(store, two_tenants, template):
    own, other = two_tenants
    with pytest.raises(Exception):
        _rows(store, template.format(own=own, other=other), [own])


def test_table_names_cannot_be_enumerated(store, two_tenants):
    own, _ = two_tenants
    with pytest.raises(Exception):
        _rows(store, "SELECT name FROM sqlite_master WHERE type='table'", [own])
    with pytest.raises(Exception):
        # even with no allow-list, SQLite's internal tables are never readable
        _rows(store, "SELECT name FROM sqlite_master", None)


def test_pragma_table_functions_are_blocked(store, two_tenants):
    own, other = two_tenants
    with pytest.raises(Exception):
        _rows(store, f"SELECT * FROM pragma_table_info('{other}')", [own])


# --- resource limits ---


def test_runaway_query_is_aborted_and_store_stays_usable(store, monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, "sql_timeout_seconds", 0.5)
    meta = store.register_csv(("n\n" + "\n".join(str(i) for i in range(300)) + "\n").encode(), document_id="cccc-3333")
    table = meta["table"]
    with pytest.raises(TimeoutError):
        _rows(store, f'SELECT count(*) FROM "{table}" a, "{table}" b, "{table}" c, "{table}" d', [table])
    # the shared connection must not be left wedged by the aborted query
    assert _rows(store, f'SELECT count(*) FROM "{table}"', [table]) == [(300,)]


def test_oversized_blob_generation_is_refused(store, two_tenants):
    own, _ = two_tenants
    with pytest.raises(Exception):
        _rows(store, "SELECT length(zeroblob(2000000000))", [own])


# --- textual pre-check: no more false positives on literals / REPLACE() ---


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM t WHERE note = 'please update; thanks'",
        "SELECT * FROM t WHERE note = 'drop it'",
        "SELECT replace(name, 'a', 'b') FROM t",
        'SELECT "update" FROM t',
    ],
)
def test_validate_select_ignores_keywords_inside_literals_and_replace_function(sql):
    _validate_select(sql)


@pytest.mark.parametrize("sql", ["SELECT 1; DROP TABLE t", "SELECT 1; SELECT 2", "SELECT 1 /* x */; DELETE FROM t"])
def test_validate_select_still_rejects_real_multi_statements(sql):
    with pytest.raises(ValueError):
        _validate_select(sql)


# --- CSV ingestion ---


def test_leading_zero_columns_are_kept_as_text(store):
    meta = store.register_csv(b"zip,age\n00123,30\n90210,25\n", document_id="dddd-4444")
    dtypes = {c["name"]: c["dtype"] for c in meta["columns"]}
    assert dtypes == {"zip": "TEXT", "age": "INTEGER"}
    assert _rows(store, f'SELECT zip FROM "{meta["table"]}" ORDER BY age DESC', [meta["table"]]) == [("00123",), ("90210",)]


@pytest.mark.parametrize("value", ["1_000", "nan", "inf", "12345678901234567890", "007"])
def test_identifier_like_or_non_finite_values_are_not_treated_as_numbers(store, value):
    meta = store.register_csv(f"v\n{value}\n1\n".encode(), document_id="eeee-5555")
    assert meta["columns"][0]["dtype"] == "TEXT"


def test_genuine_numbers_still_infer_numeric_types(store):
    meta = store.register_csv(b"i,f\n1,1.5\n-2,2e3\n", document_id="ffff-6666")
    assert [c["dtype"] for c in meta["columns"]] == ["INTEGER", "REAL"]


def test_failed_import_leaves_no_table_and_no_open_transaction(store, monkeypatch):
    class Boom(Exception):
        pass

    real_conn = store._conn

    class FailingConn:
        """Delegates to the real connection but fails the bulk INSERT."""

        def __getattr__(self, name):
            return getattr(real_conn, name)

        def executemany(self, *args, **kwargs):
            raise Boom("insert failed")

    monkeypatch.setattr(store, "_conn", FailingConn())
    with pytest.raises(Boom):
        store.register_csv(b"x\n1\n2\n", document_id="9999-0000")
    monkeypatch.setattr(store, "_conn", real_conn)
    assert store.schema_for("doc_9999_0000") is None
    assert real_conn.in_transaction is False
