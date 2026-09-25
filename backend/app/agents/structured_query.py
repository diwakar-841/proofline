"""StructuredQueryAgent: natural-language questions over tabular uploads,
answered by generating and executing SQL against a local SQLite database
instead of by grounding a computed aggregate in retrieved text chunks
(see rag/structured_store.py for why the latter can't work, and why
SQLite specifically -- stdlib-only, no compiled dependency to install on
Termux).

Two bounded LLM calls, in the same spirit as the rest of this pipeline
(see graph/pipeline.py's docstring on bounded self-correction): a cheap
router decides whether a question is even answerable this way, then a
SQL-generation call proposes a single read-only query. A SQLite execution
error (bad column name, wrong aggregate, etc.) is treated the way
agents/grader.py treats a failed groundedness check: fed back to the
model for one repair attempt instead of surfaced raw to the user.

Router and SQL-generation calls reuse the "planner" role's provider
routing -- both are the same kind of fast, structured utility call
retrieval query-planning already is (agents/retriever.py). The final
answer summarization reuses "generator", since it's the same job as
WriterAgent.generate: turn verified evidence into a user-facing sentence.
No changes to agents/llm.py's role routing were needed for this.

On any provider failure this fails closed the same way every other agent
in this pipeline does: `applicable()` returns False (falls through to the
existing text-RAG graph) rather than raising, and `run()` returns a
degraded-but-safe answer rather than an unhandled exception.
"""
from __future__ import annotations

from app.agents.llm import LLMUnavailable, call_json, last_model_call
from app.config import settings
from app.evaluation.confidence import calibrate
from app.evidence.registry import evidence_id_for_query
from app.memory import prompt_with_memory
from app.rag.structured_store import get_structured_store

ROUTER_SYSTEM = (
    "You decide whether a user question should be answered by running a "
    "SQL query against one or more structured tables, or whether it needs "
    "unstructured document search instead. Say yes for questions that "
    "count, sum, average, filter, group, sort, or otherwise compute over "
    "tabular data -- even if phrased casually. Say no for questions about "
    "prose documents, or questions the listed tables can't answer. Return "
    'JSON only as {"use_sql": true or false, "reason": "short string"}.'
)

SQL_SYSTEM = (
    "You are a careful SQLite SQL generator. Given one or more table "
    "schemas and a question, write exactly one read-only SELECT statement "
    "that answers it. Use only the listed tables and columns -- never "
    "invent a column that isn't listed. Never use INSERT, UPDATE, DELETE, "
    "DROP, ALTER, ATTACH, PRAGMA, or multiple statements. Return JSON only "
    'as {"sql": "...", "explanation": "short string"}.'
)

ANSWER_SYSTEM = (
    "You turn a SQL query result into a short, direct, plain-language "
    "answer to the user's original question. State the number or fact "
    "plainly. Never invent a value that isn't present in the result rows. "
    'Return JSON only as {"answer": "..."}.'
)

GENERATOR_UNAVAILABLE_MESSAGE = (
    "I can't run that calculation right now because the AI provider is "
    "temporarily unavailable. Please try again later."
)


class StructuredQueryAgent:
    """Stateless aside from the lazily-built store handle, same shape as
    RetrieverAgent/GraderAgent/WriterAgent (see their docstrings in this
    package for why: a module-level singleton shared across concurrent
    requests must never stash per-call state on `self`)."""

    def __init__(self) -> None:
        self.store = get_structured_store()

    def _schema_context(self, structured_docs: list[dict]) -> str:
        blocks = []
        for doc in structured_docs:
            schema = self.store.schema_for(doc["table_name"]) if doc.get("table_name") else None
            if schema is None:
                continue
            columns = ", ".join(f"{c['name']} ({c['dtype']})" for c in schema["columns"])
            blocks.append(
                f'Table "{schema["table"]}" (from file {doc["filename"]!r}, '
                f'{schema["row_count"]} rows): {columns}'
            )
        return "\n".join(blocks)

    def applicable(
        self, query: str, structured_docs: list[dict], memory_context: str = ""
    ) -> tuple[bool, list[dict]]:
        """Cheap routing check. Returns (should_use_sql, model_calls)."""
        if not structured_docs:
            return False, []
        schema_context = self._schema_context(structured_docs)
        if not schema_context:
            return False, []
        try:
            result = call_json(
                ROUTER_SYSTEM,
                f"Available tables:\n{schema_context}\n\nQuestion: "
                f"{prompt_with_memory(query, memory_context)}",
                max_tokens=300,
                role="planner",
            )
            model_calls = [{"role": "sql_router", **last_model_call()}]
            return bool(result.get("use_sql")), model_calls
        except Exception:
            # A router hiccup should degrade to the existing text-RAG path,
            # not block chat -- same fail-closed philosophy as every other
            # agent in this pipeline.
            return False, []

    def run(
        self, query: str, structured_docs: list[dict], memory_context: str = ""
    ) -> dict:
        """Returns a GraphState-shaped dict (see graph/pipeline.py) so the
        orchestrator can hand either path's output to the same response
        shaping and persistence code."""
        schema_context = self._schema_context(structured_docs)
        trace: list[dict] = [
            {"node": "structured_route", "detail": f"routed to SQL over {len(structured_docs)} table(s)"}
        ]
        model_calls: list[dict] = []
        columns: list[str] = []
        rows: list[tuple] = []
        sql: str | None = None
        last_error = ""

        # Tenant isolation: the generated SQL may only read THIS request's own
        # tables (structured_docs is already filtered to the requesting account).
        allowed_tables = [doc["table_name"] for doc in structured_docs if doc.get("table_name")]

        for attempt in range(settings.sql_max_attempts):
            prompt = (
                f"Available tables:\n{schema_context}\n\nQuestion: "
                f"{prompt_with_memory(query, memory_context)}"
            )
            if last_error:
                prompt += f"\n\nThe previous query failed with: {last_error}\nFix it and try again."
            try:
                result = call_json(SQL_SYSTEM, prompt, max_tokens=600, role="planner")
                model_calls.append({"role": "sql_generate", **last_model_call()})
                sql = str(result.get("sql", "")).strip()
                if not sql:
                    raise ValueError("model returned no SQL")
                columns, rows = self.store.run_select(
                    sql, row_limit=settings.sql_row_limit, allowed_tables=allowed_tables
                )
                trace.append({"node": "sql_execute", "detail": f"{len(rows)} row(s) returned"})
                last_error = ""
                break
            except LLMUnavailable:
                return self._degraded_state(GENERATOR_UNAVAILABLE_MESSAGE, trace, model_calls, sql=None)
            except Exception as exc:
                last_error = str(exc)
                sql = None
                trace.append({"node": "sql_repair", "detail": f"attempt {attempt + 1} failed: {last_error}"})

        if sql is None:
            message = (
                "I wasn't able to compute that from the table(s) in the knowledge base "
                "(the query kept failing: " + (last_error or "unknown error") + "). "
                "Try rephrasing, or check that the columns you're referring to exist."
            )
            return self._degraded_state(message, trace, model_calls, sql=None)

        answer = self._summarize(
            query, sql, columns, rows, model_calls, trace, memory_context
        )
        # Cite only the tables the query actually touched. Listing every uploaded
        # CSV for every answer attributed the result to files it never read.
        lowered_sql = sql.lower()
        cited_docs = [
            doc for doc in structured_docs if doc.get("table_name") and doc["table_name"].lower() in lowered_sql
        ] or structured_docs
        citations = [
            {
                "index": i + 1,
                "source": doc["filename"],
                "modality": "structured",
                "sql": sql,
                # Identifies this exact (table, query) pair as evidence -- see
                # evidence/registry.py's evidence_id_for_query. Stable across
                # turns: the same question phrased differently that happens
                # to generate the same SQL against the same table resolves to
                # the same evidence_id.
                "evidence_id": evidence_id_for_query(doc["table_name"], sql) if doc.get("table_name") else None,
            }
            for i, doc in enumerate(cited_docs)
        ]
        return {
            "answer": answer,
            "citations": citations,
            "trace": trace,
            "grounded": True,
            "relevant": True,
            "groundedness_score": 1.0,
            "critic_reason": "computed directly from the source table via SQL, not retrieved/graded text",
            "claims": [],
            "claim_coverage": 1.0,
            "query_variants": [query],
            "model_calls": model_calls,
            "correction_count": 0,
            "cache_hit": False,
            "structured_sql": sql,
            # A SQL result is exact by construction, not a fuzzy top-k
            # retrieval match, so retrieval_quality is overridden to 1.0
            # rather than computed from a (nonexistent) similarity score --
            # see evaluation/confidence.py's calibrate() docstring.
            "arbitration": {"ran": False, "reason": "deterministic SQL evidence has nothing to arbitrate", "contradictions": []},
            "confidence": calibrate(cited_docs=None, groundedness_score=1.0, retrieval_quality_override=1.0).as_dict(),
        }

    def _summarize(
        self,
        query: str,
        sql: str,
        columns: list[str],
        rows: list[tuple],
        model_calls: list[dict],
        trace: list[dict],
        memory_context: str = "",
    ) -> str:
        preview = [dict(zip(columns, row)) for row in rows[:20]]
        try:
            result = call_json(
                ANSWER_SYSTEM,
                f"Question: {prompt_with_memory(query, memory_context)}\n\n"
                f"SQL used: {sql}\n\nResult rows: {preview}",
                max_tokens=400,
                role="generator",
            )
            model_calls.append({"role": "sql_answer", **last_model_call()})
            text = str(result.get("answer") or "").strip()
            if text:
                trace.append({"node": "sql_answer", "detail": "summarized result"})
                return text
        except Exception:
            pass
        # Deterministic fallback: show the raw result instead of failing the
        # whole turn just because the summarizing call had a hiccup -- the
        # number is already known and correct, only its phrasing is missing.
        trace.append({"node": "sql_answer", "detail": "fallback: showing raw result rows"})
        if len(preview) == 1 and len(preview[0]) == 1:
            return str(next(iter(preview[0].values())))
        return f"Result: {preview}" if preview else "The query returned no rows."

    def _degraded_state(self, message: str, trace: list[dict], model_calls: list[dict], *, sql: str | None) -> dict:
        return {
            "answer": message,
            "citations": [],
            "trace": trace,
            "grounded": False,
            "relevant": False,
            "groundedness_score": 0.0,
            "critic_reason": "structured query path could not produce a verified result",
            "claims": [],
            "claim_coverage": 0.0,
            "query_variants": [],
            "model_calls": model_calls,
            "correction_count": 0,
            "cache_hit": False,
            "structured_sql": sql,
            "arbitration": {"ran": False, "reason": "no verified result to arbitrate", "contradictions": []},
            "confidence": calibrate(cited_docs=None, groundedness_score=0.0, retrieval_quality_override=1.0).as_dict(),
        }
