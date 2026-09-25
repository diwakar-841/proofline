"""Structured (tabular) data store for CSV/table-shaped uploads.

Text-passage RAG (see rag/chunking.py + rag/vector_store.py) answers
questions whose evidence is a specific, quotable passage: chunk the text,
retrieve the most similar chunks, ask an LLM to answer using only those
chunks, then grade whether every claim in the answer is literally
traceable back to them. That's the right tool for "what does this
document say about X".

It is the wrong tool for "what's the average age of patients with
diabetes" -- the answer is a computed aggregate over every row of a
table, not something any single retrieved chunk can contain, and the
groundedness critic (agents/grader.py) can never certify a derived value
as "supported by passage N" no matter how good the model is.

This module gives tabular uploads a second, purpose-built home: a local
SQLite database, one table per uploaded document, so questions about
structured data can be answered by *executing* a query against the full
dataset instead of asking an LLM to eyeball a handful of semantically
retrieved rows and hope its arithmetic (and its sample) happen to be
right. See agents/structured_query.py for the natural-language -> SQL
layer built on top of this.

Deliberately stdlib-only (`sqlite3` + `csv`): this app runs on Termux,
where a compiled-from-source dependency like DuckDB or pandas isn't a
safe bet -- there's no prebuilt Android wheel for either on PyPI, and
building DuckDB from source pulls in a `cmake` build that fails outright
on Termux/Android's NDK (its bundled libarchive expects `android_lf.h`,
which doesn't exist there). SQLite ships in every CPython build,
Termux's included, so this needs zero new pip installs.
"""
from __future__ import annotations

import csv
import io
import re
import sqlite3
import threading
import time
from collections.abc import Iterable
from pathlib import Path

from app.config import settings

_NON_IDENTIFIER = re.compile(r"[^a-zA-Z0-9_]")

# Read-only enforcement is defense in depth, not the only gate: the SQL
# generator is instructed to emit SELECT-only queries and only ever sees
# schemas for tables it was told about, but a model can still misbehave
# (or be steered via adversarial content in an uploaded file), so every
# query is independently checked here before it ever reaches SQLite.
# "replace" is deliberately NOT listed: it is also the ordinary REPLACE() string
# function, and the authorizer below already blocks the REPLACE *statement*.
_FORBIDDEN_KEYWORDS = (
    "insert", "update", "delete", "drop", "alter", "create", "attach",
    "detach", "vacuum", "pragma", "reindex", "analyze",
)

# Quoted string literals / quoted identifiers. Stripped before the textual
# checks so `WHERE note = 'please update; thanks'` is not rejected for the
# words inside the literal.
_QUOTED = re.compile(r"'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"")

# Functions the generated SQL may never call (belt and braces: extension
# loading is off by default in CPython's sqlite3, but must never be reachable).
_DENIED_FUNCTIONS = frozenset({"load_extension"})


def _safe_table_name(document_id: str) -> str:
    """SQLite identifiers can't contain hyphens; document ids are UUIDs."""
    return "doc_" + _NON_IDENTIFIER.sub("_", document_id)


def _validate_select(sql: str) -> None:
    """Fast textual pre-check: reject anything that isn't a single,
    read-only SELECT (optionally preceded by a WITH clause).

    This exists for a clear, specific error message fed back into the SQL
    repair loop (see agents/structured_query.py's retry prompt) on the
    obvious cases -- it is intentionally NOT the actual security boundary.
    A regex/keyword blocklist over SQL text can always be defeated by
    syntax it didn't anticipate (a keyword it forgot to list, an unusual
    comment, a dialect quirk). The real enforcement is `_authorizer`
    below, which runs inside SQLite itself as it plans the statement and
    is applied to every call in `run_select` regardless of what this
    function does or doesn't catch.
    """
    stripped = sql.strip().rstrip(";")
    if not stripped:
        raise ValueError("empty query")
    skeleton = _QUOTED.sub("''", stripped)
    if ";" in skeleton:
        raise ValueError("multiple statements are not allowed")
    if not re.match(r"(?is)^\s*(with\b.*)?select\b", skeleton):
        raise ValueError("only SELECT statements are allowed")
    lowered = skeleton.lower()
    for keyword in _FORBIDDEN_KEYWORDS:
        if re.search(rf"\b{keyword}\b", lowered):
            raise ValueError(f"'{keyword}' is not allowed in a read-only query")


def _make_authorizer(allowed_tables: Iterable[str] | None):
    """Build SQLite's per-operation authorizer -- the actual enforcement
    boundary for LLM-generated SQL, underneath `_validate_select` above.

    Installed on the connection only for the duration of a `run_select`
    call (see below). SQLite invokes it once per operation as it *compiles*
    the statement, with the real resolved action -- not a string pattern --
    so it can't be tricked by anything that fools a text-based check:
    comments, unusual whitespace, a function name a keyword list didn't
    anticipate, etc. Reading data (SELECT / column reads / calling a SQL
    function such as COUNT or AVG) is allowed; anything else --
    INSERT/UPDATE/DELETE, DROP/ALTER/CREATE, ATTACH/DETACH, PRAGMA,
    transactions, triggers, recursive CTEs -- returns SQLITE_DENY.

    Tenant isolation: every uploaded CSV of every account lives in this ONE
    SQLite file. If reads were allowed on any table, a question such as
    "list all tables" (`SELECT name FROM sqlite_master`) followed by a
    `SELECT * FROM doc_<other-account's-id>` would read another tenant's data
    -- the prompt only *asks* the model to stay inside its own tables, and the
    question itself is untrusted input. So when `allowed_tables` is given,
    reading any other table is denied here, in the engine. SQLite's internal
    `sqlite_*` tables are always denied.
    """
    allowed = None if allowed_tables is None else {t.lower() for t in allowed_tables}

    def _authorizer(action: int, arg1: str | None, arg2: str | None, db_name: str | None, trigger_name: str | None) -> int:
        if action == sqlite3.SQLITE_SELECT:
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_READ:
            table = (arg1 or "").lower()
            if table.startswith("sqlite_"):
                return sqlite3.SQLITE_DENY
            if allowed is not None and table not in allowed:
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_FUNCTION:
            return sqlite3.SQLITE_DENY if (arg2 or "").lower() in _DENIED_FUNCTIONS else sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    return _authorizer


# Deliberately strict: only plain ASCII decimal literals count as numbers.
_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.[0-9]*|\.[0-9]+|[0-9]+)(?:[eE][+-]?[0-9]+)?")
_INT64_MIN, _INT64_MAX = -(2**63), 2**63 - 1


def _is_int_literal(raw: str) -> bool:
    if not _INT_RE.fullmatch(raw):
        return False
    digits = raw.lstrip("+-")
    if len(digits) > 1 and digits.startswith("0"):
        return False  # "00123": a ZIP code / id / phone number, not the number 123
    return _INT64_MIN <= int(raw) <= _INT64_MAX


def _is_float_literal(raw: str) -> bool:
    if _INT_RE.fullmatch(raw):
        # integer-shaped values are numeric only if they are valid ints (no
        # leading zeros, fit in 64 bits); otherwise they are identifiers.
        return _is_int_literal(raw)
    if not _FLOAT_RE.fullmatch(raw):
        return False
    try:
        return float(raw) not in (float("inf"), float("-inf"))
    except (ValueError, OverflowError):
        return False


def _infer_column_type(values: list[str]) -> str:
    """SQLite column affinity for a column, given every raw string value
    in it ("" is treated as NULL and skipped when deciding)."""
    saw_value = False
    is_int = True
    is_float = True
    for raw in values:
        if raw == "":
            continue
        saw_value = True
        candidate = raw.strip()
        # Python's int()/float() also accept "1_000", "nan", "inf" and zero-padded
        # identifiers ("00123" -> 123, silently destroying the leading zeros of
        # ZIP codes / ids / phone numbers), so validate the *shape* explicitly.
        if is_int and not _is_int_literal(candidate):
            is_int = False
        if is_float and not _is_float_literal(candidate):
            is_float = False
        if not is_int and not is_float:
            break
    if not saw_value:
        return "TEXT"
    if is_int:
        return "INTEGER"
    if is_float:
        return "REAL"
    return "TEXT"


def _coerce(raw: str, dtype: str):
    if raw == "":
        return None
    if dtype == "INTEGER":
        return int(raw)
    if dtype == "REAL":
        return float(raw)
    return raw


class StructuredStore:
    """One SQLite database file, one table per structured document.

    Mirrors VectorStore's own locking story (rag/vector_store.py): a
    single RLock guards every access -- not just schema mutation --
    because a plain sqlite3 connection is not safe for concurrent use
    from multiple threads on its own, and this store is shared across
    FastAPI's request-handling threads.
    """

    def __init__(self) -> None:
        db_path = Path(settings.structured_db_path).expanduser()
        if not db_path.is_absolute():
            # Same reasoning as VectorStore._index_path: anchor a relative
            # path to this backend package instead of the process's cwd.
            backend_root = Path(__file__).resolve().parents[2]
            db_path = (backend_root / db_path).resolve()
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db_path = db_path
        self._lock = threading.RLock()
        # check_same_thread=False: FastAPI's sync route handlers can run on
        # different worker threads across requests. Safety comes from
        # self._lock wrapping every access below, not from sqlite3's own
        # (otherwise-relevant) same-thread check.
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            # Caps any single string/blob (Python 3.11+), so generated SQL such as
            # zeroblob(2e9) / randomblob(...) cannot allocate gigabytes.
            if hasattr(self._conn, "setlimit"):
                self._conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 10_000_000)

    def register_csv(self, content: bytes, document_id: str) -> dict:
        """Parse `content` as CSV and load it into its own table.

        Returns a schema summary (table name, columns with dtypes, and row
        count) used both to store on the Document row and to give the
        SQL-generation prompt something concrete to work from.
        """
        text = content.decode("utf-8-sig", errors="replace")
        reader = csv.reader(io.StringIO(text))
        try:
            header = next(reader)
        except StopIteration:
            raise ValueError("CSV has no header row")
        raw_rows = [row for row in reader if any(cell.strip() for cell in row)]
        if not raw_rows:
            raise ValueError("CSV has no rows")

        columns: list[str] = []
        seen: set[str] = set()
        for i, name in enumerate(header):
            normalized = _NON_IDENTIFIER.sub("_", name).strip("_") or f"col_{i}"
            while normalized in seen:
                normalized = f"{normalized}_{i}"
            seen.add(normalized)
            columns.append(normalized)
        width = len(columns)

        # Pad/truncate ragged rows instead of failing the whole upload over
        # one malformed line -- a single short/long row shouldn't block an
        # otherwise-good file from being queryable at all.
        rows: list[list[str]] = []
        for row in raw_rows:
            if len(row) < width:
                row = row + [""] * (width - len(row))
            elif len(row) > width:
                row = row[:width]
            rows.append(row)

        dtypes = [_infer_column_type([row[i] for row in rows]) for i in range(width)]
        coerced_rows = [tuple(_coerce(row[i], dtypes[i]) for i in range(width)) for row in rows]

        table = _safe_table_name(document_id)
        column_defs = ", ".join(f'"{c}" {t}' for c, t in zip(columns, dtypes))
        placeholders = ", ".join("?" for _ in columns)
        with self._lock:
            try:
                self._conn.execute(f'DROP TABLE IF EXISTS "{table}"')
                self._conn.execute(f'CREATE TABLE "{table}" ({column_defs})')
                self._conn.executemany(f'INSERT INTO "{table}" VALUES ({placeholders})', coerced_rows)
                self._conn.commit()
            except Exception:
                # A failed import used to leave a half-filled table behind AND an
                # open transaction on the shared connection, which the next
                # unrelated commit() would then have committed.
                self._conn.rollback()
                try:
                    self._conn.execute(f'DROP TABLE IF EXISTS "{table}"')
                    self._conn.commit()
                except sqlite3.Error:
                    pass
                raise

        return {
            "table": table,
            "columns": [{"name": c, "dtype": t} for c, t in zip(columns, dtypes)],
            "row_count": len(coerced_rows),
        }

    def schema_for(self, table: str) -> dict | None:
        with self._lock:
            exists = self._conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)
            ).fetchone()
            if not exists:
                return None
            # PRAGMA table_info columns: (cid, name, type, notnull, dflt_value, pk)
            columns = self._conn.execute(f'PRAGMA table_info("{table}")').fetchall()
            row_count = self._conn.execute(f'SELECT count(*) FROM "{table}"').fetchone()[0]
        return {
            "table": table,
            "columns": [{"name": c[1], "dtype": c[2] or "TEXT"} for c in columns],
            "row_count": row_count,
        }

    def run_select(
        self, sql: str, *, row_limit: int, allowed_tables: Iterable[str] | None = None
    ) -> tuple[list[str], list[tuple]]:
        """Execute a validated, sandboxed read-only query and return
        (columns, rows).

        Independent checks gate this, in order: `_validate_select` for a fast,
        specific error message on the obvious cases, then SQLite's own
        authorizer (see `_make_authorizer`) as the real boundary, restricted to
        `allowed_tables` (the caller's own tables -- pass it for anything that
        originates from a user question). A progress handler aborts a query
        that runs longer than `settings.sql_timeout_seconds`: without it a
        runaway cross join would hold this store's single lock -- and stall
        every other user's structured query -- indefinitely.

        The authorizer and progress handler are installed only for this call
        and always removed afterwards, even on error -- this connection is
        shared with `register_csv`/`drop_table`, which legitimately need to
        create, populate, and drop tables.
        """
        _validate_select(sql)
        deadline = time.monotonic() + settings.sql_timeout_seconds
        with self._lock:
            self._conn.set_authorizer(_make_authorizer(allowed_tables))
            self._conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
            try:
                cursor = self._conn.execute(sql)
                columns = [d[0] for d in cursor.description]
                rows = cursor.fetchmany(row_limit)
            except sqlite3.OperationalError as exc:
                if "interrupted" in str(exc).lower():
                    raise TimeoutError(
                        f"query exceeded the {settings.sql_timeout_seconds:g}s time limit"
                    ) from exc
                raise
            finally:
                self._conn.set_progress_handler(None, 0)
                self._conn.set_authorizer(None)
        return columns, rows

    def drop_table(self, table: str) -> None:
        with self._lock:
            self._conn.execute(f'DROP TABLE IF EXISTS "{table}"')
            self._conn.commit()

    def status(self) -> dict:
        with self._lock:
            count = self._conn.execute(
                "SELECT count(*) FROM sqlite_master WHERE type = 'table' AND name LIKE 'doc_%'"
            ).fetchone()[0]
        return {"backend": "sqlite3", "tables": count, "db_path": str(self._db_path)}

    def list_tables(self) -> set[str]:
        """Every `doc_*` table currently in the SQLite database, regardless
        of whether a Postgres Document row still references it. Used by
        scripts/reconcile_ingestion.py to find tables orphaned by a crash
        between register_csv() committing and the owning Document row
        being written (or vice versa) -- see
        app/api/routes_documents.py's ingestion-state handling.
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name LIKE 'doc_%'"
            ).fetchall()
        return {row[0] for row in rows}


_store: StructuredStore | None = None
_store_lock = threading.Lock()


def get_structured_store() -> StructuredStore:
    global _store
    if _store is None:
        with _store_lock:
            if _store is None:
                _store = StructuredStore()
    return _store
