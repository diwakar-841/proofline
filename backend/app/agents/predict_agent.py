"""PredictAgent: answers "what will happen for a new, hypothetical case"
questions over structured tabular uploads.

This is a third route alongside agents/structured_query.py's aggregate-SQL
path. "What's the average X" is answered by executing SQL over existing
rows. "Will a *new* customer with these attributes churn" has no existing
row to run a query against at all -- it needs a model fit to the
historical rows, plus a plain-language account of *why* the model landed
where it did.

That "why" is exactly the part a generic LLM will happily hallucinate if
you put a model behind a chat interface without this agent: ask a
chatbot why a classifier predicted something and it will confidently
invent a plausible-sounding reason that may have nothing to do with what
the model actually weighed. This agent doesn't let the LLM invent that
reason. It computes the model's real per-feature contributions
(rag/model_store.py -- exact by construction, see that module's
docstring for why a linear/logistic model was chosen specifically so
this doesn't need a SHAP-style approximation), formats them as numbered
"evidence passages" exactly like retrieved document chunks, and routes
them through the *same* WriterAgent/GraderAgent pipeline that grades
every text-RAG answer. agents/grader.py's existing citation-regex and
claim-coverage checks (see grade_answer()) therefore catch an invented
explanation here exactly the way they catch a hallucinated document
quote -- no new grading logic was needed for this agent to inherit that
guarantee.

Same fail-closed philosophy as every other agent in this pipeline
(see structured_query.py's docstring): `applicable()` returns False on
any hiccup (falls through to SQL/text-RAG), and `run()` returns a
degraded-but-honest answer rather than raising.
"""
from __future__ import annotations

import re

from app.agents import arbiter
from app.agents.grader import GraderAgent
from app.agents.llm import LLMUnavailable, call_json, last_model_call
from app.agents.writer import GENERATOR_UNAVAILABLE_MESSAGE as WRITER_UNAVAILABLE_MESSAGE
from app.agents.writer import WriterAgent
from app.config import settings
from app.evaluation.confidence import calibrate
from app.evidence.registry import attach_evidence_ids, evidence_id_for_model
from app.memory import prompt_with_memory
from app.rag.model_store import (
    ModelTrainingError,
    PredictionExplanation,
    TrainedModel,
    _name_tokens,
    _to_float,
    explain,
    get_model_store,
)
from app.rag.structured_store import get_structured_store

ROUTER_SYSTEM = (
    "You decide whether a user question is asking to PREDICT or ESTIMATE an "
    "outcome for a new, hypothetical case described in the question itself "
    "(e.g. 'will a customer with 2 months tenure on a month-to-month plan "
    "churn', 'what price would a 3-bedroom house in this data sell for'), "
    "as opposed to computing a statistic over EXISTING rows (a different, "
    "SQL-answerable question -- 'what is the average price') or asking "
    "about prose documents. Say yes only when the question both names a "
    "target outcome that could plausibly be a column in one of the listed "
    "tables AND describes specific attribute values for a new case. Return "
    'JSON only as {"use_predict": true or false, "reason": "short string"}.'
)

PARSE_SYSTEM = (
    "Given a table schema and a prediction question, identify (a) which "
    "listed column is the target being predicted, and (b) the input values "
    "for the OTHER listed columns implied by the question. Use column names "
    "exactly as listed -- never invent one. Omit a column from \"input\" if "
    "the question doesn't specify a value for it; do not guess. Return JSON "
    'only as {"target_column": "...", "input": {"col": value, ...}}.'
)

GENERATOR_UNAVAILABLE_MESSAGE = (
    "I can't generate that prediction right now because the AI provider is "
    "temporarily unavailable. Please try again later. (Tip: writing the inputs "
    "as 'ColumnName = value' pairs lets me read them without the AI provider.)"
)

# ---------------------------------------------------------------------------
# Deterministic (no-LLM) understanding of the most common prediction phrasing:
#
#   "Predict whether a new customer will churn or not.
#    Customer details: Age = 39, Income = 43000, MonthlyUsage = 10, SupportCalls = 7."
#
# Every "Column = value" pair naming a real column is read with a regex, and
# the target is the one remaining column the question talks about ("churn").
# Nothing is invented: a column has to appear in the schema, a numeric column
# has to get a readable number, and anything ambiguous falls back to the LLM
# parser exactly as before. This exists because the whole prediction feature
# used to hinge on two flaky LLM calls (router + parser) *before* any model was
# even fit -- one rate-limited response and a perfectly answerable question
# fell through to text-RAG and came back as "provider unavailable".
# ---------------------------------------------------------------------------
_PREDICTIVE_WORDS = re.compile(
    r"\b(predict\w*|forecast\w*|estimate\w*|will|would|likely|likelihood|probability|chance|going to|expected to|expect)\b",
    re.IGNORECASE,
)
_AGGREGATE_WORDS = re.compile(
    r"\b(average|avg|mean|median|sum|total|count|how many|maximum|max|minimum|min|percent(?:age)? of|group by)\b",
    re.IGNORECASE,
)
_NUMBER_AT = re.compile(
    r"(?:rs\.?|inr|usd)?\s*[\u20b9$\u20ac\u00a3]?\s*[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?",
    re.IGNORECASE,
)
_QUOTED_AT = re.compile(r"\"([^\"]*)\"|'([^']*)'")
_WORD_RUN_AT = re.compile(r"[A-Za-z][A-Za-z0-9_\-/ ]*")
_RUN_TERMINATORS = re.compile(r"\s+(?:and|with|but|then|who|that|for|so)\b", re.IGNORECASE)
_ASSIGN_OPERATOR = r"\s*(?:=|:|\bis\b|\bof\b|\bequals?\b|\bat\b)\s*"
# Words that describe the *kind of row* rather than a column ("new customer").
_GENERIC_TOKENS = {"customer", "customers", "user", "users", "new", "value", "total", "count", "number", "num", "type", "date", "flag", "status"}
_NUMERIC_DTYPES = {"INTEGER", "REAL", "NUMERIC", "FLOAT", "DOUBLE"}


class PredictAgent:
    """Stateless aside from the lazily-built store handles -- same shape as
    every other agent in this package (see their docstrings for why a
    module-level singleton must never stash per-request state on self)."""

    def __init__(self) -> None:
        self.structured_store = get_structured_store()
        self.model_store = get_model_store()
        self.writer = WriterAgent()
        self.grader = GraderAgent()

    def _schema_context(self, structured_docs: list[dict]) -> str:
        # Same shape as StructuredQueryAgent._schema_context -- kept as an
        # independent copy rather than a shared helper, matching this
        # package's existing pattern of each agent being self-contained
        # (see e.g. retriever.py/grader.py/writer.py: no shared base class).
        blocks = []
        for doc in structured_docs:
            schema = self.structured_store.schema_for(doc["table_name"]) if doc.get("table_name") else None
            if schema is None:
                continue
            columns = ", ".join(f"{c['name']} ({c['dtype']})" for c in schema["columns"])
            blocks.append(
                f'Table "{schema["table"]}" (from file {doc["filename"]!r}, '
                f'{schema["row_count"]} rows): {columns}'
            )
        return "\n".join(blocks)

    # ------------------------------------------------------------------
    # Deterministic parsing helpers (see the module-level comment above)
    # ------------------------------------------------------------------
    @staticmethod
    def _label_regex(column: str) -> str:
        tokens = _name_tokens(column) or [column.lower()]
        return r"[\s_\-]*".join(re.escape(t) for t in tokens)

    def _explicit_inputs(self, query: str, schema: dict) -> dict:
        """Reads 'Column = value' / 'Column: value' / 'Column is value' pairs
        for columns that really exist in `schema`. A numeric column must get
        a readable number; anything else is skipped rather than guessed."""
        dtypes = {c["name"]: str(c["dtype"]).upper() for c in schema["columns"]}
        patterns = {
            col: re.compile(rf"(?<![A-Za-z0-9]){self._label_regex(col)}(?![A-Za-z0-9]){_ASSIGN_OPERATOR}", re.IGNORECASE)
            for col in dtypes
        }
        found: dict = {}
        for col, pattern in patterns.items():
            for match in pattern.finditer(query):
                start = match.end()
                number = _NUMBER_AT.match(query, start)
                quoted = _QUOTED_AT.match(query, start)
                if dtypes[col] in _NUMERIC_DTYPES:
                    if not number:
                        continue
                    value = _to_float(number.group(0))
                    if value is None:
                        continue
                    found[col] = int(value) if float(value).is_integer() else value
                    break
                if quoted:
                    found[col] = quoted.group(1) if quoted.group(1) is not None else quoted.group(2)
                    break
                run = _WORD_RUN_AT.match(query, start)
                if not run:
                    continue
                text = run.group(0)
                cut = _RUN_TERMINATORS.search(text)
                if cut:
                    text = text[: cut.start()]
                # stop before the next column name if the user left out a comma
                for other, other_pattern in patterns.items():
                    if other == col:
                        continue
                    other_match = re.search(
                        rf"(?<![A-Za-z0-9]){self._label_regex(other)}(?![A-Za-z0-9])", text, re.IGNORECASE
                    )
                    if other_match:
                        text = text[: other_match.start()]
                text = text.strip(" -/_")
                if text:
                    found[col] = text
                    break
        return found

    @staticmethod
    def _guess_target(query: str, schema: dict, assigned: set[str]) -> str | None:
        """The column the question is *asking about*: named in the question
        (allowing 'churn' -> 'Churned'/'churn_status') but not given a value."""
        words = set(re.findall(r"[a-z]+", query.lower()))
        scores: dict[str, int] = {}
        for column in schema["columns"]:
            name = column["name"]
            if name in assigned:
                continue
            tokens = [t for t in _name_tokens(name) if len(t) >= 3 and t not in _GENERIC_TOKENS]
            if not tokens or tokens == ["id"]:
                continue
            score = 0
            for token in tokens:
                for word in words:
                    if word == token or (
                        len(token) >= 4 and len(word) >= 4 and (word.startswith(token) or token.startswith(word))
                    ):
                        score += len(token)
                        break
            if score:
                scores[name] = score
        if not scores:
            return None
        best = max(scores.values())
        winners = [name for name, score in scores.items() if score == best]
        return winners[0] if len(winners) == 1 else None  # ambiguous -> let the LLM parser decide

    def _heuristic_parse(self, query: str, structured_docs: list[dict]) -> dict | None:
        best: dict | None = None
        for doc in structured_docs:
            schema = self.structured_store.schema_for(doc["table_name"]) if doc.get("table_name") else None
            if schema is None:
                continue
            inputs = self._explicit_inputs(query, schema)
            target = self._guess_target(query, schema, set(inputs))
            if target:
                inputs.pop(target, None)
            candidate = {
                "doc": doc,
                "schema": schema,
                "target": target,
                "inputs": inputs,
                "confident": bool(target) and len(inputs) >= 1,
                "score": len(inputs) * 2 + (1 if target else 0),
            }
            if best is None or candidate["score"] > best["score"]:
                best = candidate
        return best

    @staticmethod
    def _clean_inputs(raw_inputs: dict, schema: dict, target_column: str) -> dict:
        """Maps whatever keys the parser produced onto real column names
        (case/underscore-insensitive) and drops the target and unknown keys.
        Without this, {"age": 39} for a column called "Age" was silently
        ignored and the feature was treated as 'not specified'."""
        by_key = {re.sub(r"[^a-z0-9]", "", c["name"].lower()): c["name"] for c in schema["columns"]}
        cleaned: dict = {}
        for key, value in (raw_inputs or {}).items():
            column = by_key.get(re.sub(r"[^a-z0-9]", "", str(key).lower()))
            if column is None or column == target_column or value is None or value == "":
                continue
            cleaned[column] = value
        return cleaned

    def applicable(
        self, query: str, structured_docs: list[dict], memory_context: str = ""
    ) -> tuple[bool, list[dict]]:
        """Cheap routing check. Returns (should_predict, model_calls)."""
        if not structured_docs:
            return False, []
        schema_context = self._schema_context(structured_docs)
        if not schema_context:
            return False, []

        # Unambiguous "predict ... Column = value, Column = value" questions
        # are routed without spending (or depending on) an LLM call.
        heuristic = self._heuristic_parse(query, structured_docs)
        if (
            heuristic
            and heuristic["confident"]
            and _PREDICTIVE_WORDS.search(query)
            and not _AGGREGATE_WORDS.search(query)
        ):
            return True, []

        try:
            result = call_json(
                ROUTER_SYSTEM,
                f"Available tables:\n{schema_context}\n\nQuestion: "
                f"{prompt_with_memory(query, memory_context)}",
                max_tokens=300,
                role="planner",
            )
            model_calls = [{"role": "predict_router", **last_model_call()}]
            return bool(result.get("use_predict")), model_calls
        except Exception:
            # Router hiccup degrades to the existing SQL/text-RAG path --
            # same fail-closed philosophy as every other agent here.
            return False, []

    def _find_table(self, structured_docs: list[dict], target_column: str) -> tuple[dict, dict] | tuple[None, None]:
        for doc in structured_docs:
            schema = self.structured_store.schema_for(doc["table_name"]) if doc.get("table_name") else None
            if schema and any(c["name"] == target_column for c in schema["columns"]):
                return doc, schema
        return None, None

    def run(
        self, query: str, structured_docs: list[dict], memory_context: str = ""
    ) -> dict:
        """Returns a GraphState-shaped dict (see graph/pipeline.py) so the
        orchestrator can hand this path's output to the same response
        shaping and persistence code as the SQL and text-RAG paths."""
        schema_context = self._schema_context(structured_docs)
        trace: list[dict] = [
            {"node": "predict_route", "detail": f"routed to predictive modeling over {len(structured_docs)} table(s)"}
        ]
        model_calls: list[dict] = []

        # 1) Understand the question: deterministic first, LLM only when the
        #    phrasing isn't plain 'Column = value' pairs.
        heuristic = self._heuristic_parse(query, structured_docs)
        if heuristic and heuristic["confident"]:
            doc, schema = heuristic["doc"], heuristic["schema"]
            target_column = heuristic["target"]
            input_values = dict(heuristic["inputs"])
            parsed_by = "pattern match on 'column = value' pairs"
        else:
            try:
                parsed = call_json(
                    PARSE_SYSTEM,
                    f"Available tables:\n{schema_context}\n\nQuestion: "
                    f"{prompt_with_memory(query, memory_context)}",
                    max_tokens=600,
                    role="planner",
                )
                model_calls.append({"role": "predict_parse", **last_model_call()})
            except LLMUnavailable:
                return self._degraded(GENERATOR_UNAVAILABLE_MESSAGE, trace, model_calls)
            except Exception:
                return self._degraded(
                    "I couldn't identify what to predict from that question -- try naming the target "
                    "outcome and the specific input values explicitly.",
                    trace,
                    model_calls,
                )
            target_column = str(parsed.get("target_column") or "").strip()
            raw_inputs = parsed.get("input") or {}
            if not isinstance(raw_inputs, dict):
                raw_inputs = {}
            doc, schema = self._find_table(structured_docs, target_column)
            if doc is None or schema is None:
                return self._degraded(
                    f"'{target_column or '(none identified)'}' isn't a column in any uploaded table, "
                    "so I can't fit a model to predict it.",
                    trace,
                    model_calls,
                )
            input_values = self._clean_inputs(raw_inputs, schema, target_column)
            # Values the user wrote out explicitly beat the LLM's reading of them.
            for column, value in self._explicit_inputs(query, schema).items():
                if column != target_column:
                    input_values[column] = value
            parsed_by = "LLM parser"
        trace.append(
            {"node": "predict_parse", "detail": f"target={target_column!r} table={schema['table']!r} (via {parsed_by})"}
        )

        # 2) Fit (or reuse) the model on the historical rows.
        columns, rows = self.structured_store.run_select(
            f'SELECT * FROM "{schema["table"]}"',
            row_limit=settings.predict_max_training_rows,
            allowed_tables=[schema["table"]],
        )
        row_dicts = [dict(zip(columns, r)) for r in rows]
        if len(row_dicts) < settings.predict_min_training_rows:
            return self._degraded(
                f"Only {len(row_dicts)} historical row(s) are available in {doc['filename']!r} -- "
                f"that's not enough data to fit a reliable model (need at least "
                f"{settings.predict_min_training_rows}).",
                trace,
                model_calls,
            )

        try:
            model = self.model_store.get_or_train(schema["table"], target_column, row_dicts)
            explanation = explain(model, input_values)
        except ModelTrainingError as exc:
            return self._degraded(str(exc), trace, model_calls)
        except Exception as exc:  # never let a numeric edge case kill the whole turn
            return self._degraded(f"The prediction model could not be evaluated for this input ({exc}).", trace, model_calls)

        trace.append(
            {
                "node": "predict_explain",
                "detail": f"{model.kind} model ({model.metric_name}={model.metric_value:.3f}, "
                f"n={model.train_row_count}) -> {explanation.prediction!r}",
            }
        )
        passages = self._passages_from_explanation(model, explanation, doc, input_values)

        # 3) Explain it. The LLM writes/grades the narrative when it can; the
        #    numbers themselves never depend on it.
        answer, gen_calls = self.writer.generate(query, passages, memory_context)
        model_calls += gen_calls
        template_used = False
        grade: dict

        if self._writer_failed(answer, gen_calls):
            answer, grade = self._template_answer(model, explanation, passages, input_values, doc)
            grade["claims"] = attach_evidence_ids(grade["claims"], passages)
            template_used = True
            trace.append(
                {
                    "node": "predict_generate",
                    "detail": "AI writer unavailable -- answered directly from the computed model output",
                }
            )
            correction_count = 0
        else:
            grade, grade_calls = self.grader.grade_answer(
                prompt_with_memory(query, memory_context), passages, answer
            )
            model_calls += grade_calls
            trace.append({"node": "predict_generate", "detail": f"draft grounded={grade['grounded']} score={grade['score']:.2f}"})

            correction_count = 0
            if not grade["grounded"] and correction_count < settings.max_generation_retries:
                answer, rev_calls = self.writer.revise(
                    query, passages, answer, grade["reason"], memory_context
                )
                model_calls += rev_calls
                grade, more_grade_calls = self.grader.grade_answer(
                    prompt_with_memory(query, memory_context), passages, answer
                )
                model_calls += more_grade_calls
                correction_count += 1
                trace.append({"node": "predict_repair", "detail": f"repaired draft grounded={grade['grounded']} score={grade['score']:.2f}"})

            if self._writer_failed(answer, []) or not (
                grade["grounded"] and grade["relevant"] and grade["score"] >= settings.min_groundedness_score
            ):
                # The LLM narrative could not be verified (or vanished during
                # the repair pass). The computed numbers are still exact, so
                # give the user a plain statement built straight from them
                # instead of an unverified paragraph or an outage message.
                answer, grade = self._template_answer(model, explanation, passages, input_values, doc)
                grade["claims"] = attach_evidence_ids(grade["claims"], passages)
                template_used = True
                trace.append(
                    {
                        "node": "predict_template",
                        "detail": "LLM narrative could not be verified -- replaced with a statement built directly from the computed model output",
                    }
                )

        verified = grade["grounded"] and grade["relevant"] and grade["score"] >= settings.min_groundedness_score
        citations = [
            {"index": i + 1, "source": p["source"], "modality": "model_evidence", "score": 1.0, "evidence_id": p.get("evidence_id")}
            for i, p in enumerate(passages)
        ]
        outcome_confidence = explanation.probability
        if outcome_confidence is not None and explanation.prediction != model.positive_class:
            outcome_confidence = 1.0 - outcome_confidence

        # How much the underlying model's fit itself deserves trust,
        # independent of whether the narrative explaining it was verified --
        # see evaluation/confidence.py's calibrate() docstring on
        # `model_fit_quality`. Regression (r2) is used directly (clamped:
        # r2 can go negative for a poor fit); classification is normalized
        # as the model's improvement over a naive majority-class baseline,
        # so "80% accurate" reads as weak evidence when 80% of rows already
        # share the majority class, not as a flat 0.8.
        if model.kind == "regression":
            model_fit_quality = max(0.0, min(1.0, model.metric_value))
        elif model.baseline_accuracy is not None:
            headroom = max(1e-6, 1.0 - model.baseline_accuracy)
            model_fit_quality = max(0.0, min(1.0, (model.metric_value - model.baseline_accuracy) / headroom))
        else:
            model_fit_quality = max(0.0, min(1.0, model.metric_value))

        if template_used:
            # No LLM narrative was verified against -- nothing for a second,
            # independently-routed verifier to check either.
            arbitration = {"ran": False, "reason": "template answer has no LLM grading pass to arbitrate", "contradictions": []}
        else:
            primary_role = "validator" if grade.get("validator") == "validator-router" else "critic"
            arbitration, arb_calls = arbiter.arbitrate(query, passages, answer, grade, primary_role)
            model_calls += arb_calls

        confidence_breakdown = calibrate(
            cited_docs=None,
            groundedness_score=grade["score"],
            arbitration=arbitration,
            model_fit_quality=model_fit_quality,
            retrieval_quality_override=1.0,
        ).as_dict()

        return {
            "answer": answer,
            "citations": citations,
            "trace": trace,
            "grounded": grade["grounded"],
            "relevant": grade["relevant"],
            "groundedness_score": grade["score"],
            "critic_reason": grade["reason"],
            "claims": grade["claims"],
            "claim_coverage": grade["claim_coverage"],
            "query_variants": [query],
            "model_calls": model_calls,
            "correction_count": correction_count,
            "cache_hit": False,
            "arbitration": arbitration,
            "confidence": confidence_breakdown,
            "predicted_outcome": {
                "target_column": target_column,
                "value": explanation.prediction,
                # probability of `positive_class`; `confidence` is the
                # probability of the value actually predicted
                "probability": explanation.probability,
                "positive_class": model.positive_class,
                "confidence": outcome_confidence,
                "model_kind": model.kind,
                "model_metric": {"name": model.metric_name, "value": round(model.metric_value, 4)},
                "baseline_accuracy": None if model.baseline_accuracy is None else round(model.baseline_accuracy, 4),
                "training_rows": model.train_row_count,
                "input_values": input_values,
                "assumed_features": explanation.assumed_features,
                "unseen_categories": explanation.unseen_categories,
                "ignored_columns": model.ignored_columns,
                "verified_explanation": verified,
                "answer_source": "template" if template_used else "llm",
            },
        }

    @staticmethod
    def _writer_failed(answer: str, calls: list[dict]) -> bool:
        """True when `answer` is an outage placeholder or the local
        no-model stub, not a real drafted explanation."""
        text = (answer or "").strip()
        if not text or text == WRITER_UNAVAILABLE_MESSAGE:
            return True
        return any(c.get("degraded") for c in calls)

    # ------------------------------------------------------------------
    # Evidence passages + deterministic answer
    # ------------------------------------------------------------------
    @staticmethod
    def _shown(value) -> str:
        if isinstance(value, float):
            return str(int(value)) if value.is_integer() else str(round(value, 4))
        return str(value)

    def _passages_from_explanation(
        self,
        model: TrainedModel,
        explanation: PredictionExplanation,
        doc: dict,
        input_values: dict | None = None,
    ) -> list[dict]:
        """Real, computed numbers formatted exactly like WriterAgent's other
        context passages -- see writer.py's WRITER_SYSTEM, which already
        instructs the model to answer using ONLY the numbered passages and
        cite them [1], [2]. Nothing about the writer/grader needed to
        change for this to work: a feature's exact contribution is just a
        different kind of "passage" to cite.

        Order (relied on by _template_answer): [1] the verdict, then one
        passage per feature by descending impact, then the score baseline,
        then the model-fit quality."""
        input_values = input_values or {}
        source = f"model:{model.table}:{model.target_column}"
        passages: list[dict] = []

        def add(kind: str, text: str, feature: str | None = None) -> None:
            # A deterministic evidence_id per passage (see
            # evidence/registry.py's evidence_id_for_model), discriminated by
            # which part of the explanation this is (`kind`/`feature`) plus
            # the exact input the prediction was made for -- so the same
            # feature's contribution passage for the same input always
            # resolves to the same evidence_id across turns.
            evidence_id = evidence_id_for_model(
                model.table, model.target_column, {**input_values, "kind": kind, "feature": feature or ""}
            )
            passages.append({
                "text": text,
                "source": source,
                "modality": "model_evidence",
                "kind": kind,
                "feature": feature,
                "evidence_id": evidence_id,
            })

        if explanation.probability is not None:
            p_pos = explanation.probability
            p_pred = p_pos if explanation.prediction == model.positive_class else 1.0 - p_pos
            add(
                "verdict",
                f"For the described case the model predicts '{model.target_column}' = '{explanation.prediction}', "
                f"with probability {p_pred:.3f} for that outcome (probability {p_pos:.3f} of "
                f"'{model.positive_class}', {1.0 - p_pos:.3f} of '{model.negative_class}').",
            )
        else:
            add(
                "verdict",
                f"For the described case the model predicts '{model.target_column}' = {explanation.prediction:.3f}.",
            )

        ranked = sorted(explanation.contributions.items(), key=lambda kv: abs(kv[1]), reverse=True)
        for name, contribution in ranked:
            note = ""
            if name in explanation.assumed_features:
                note = " (no usable value was given in the question -- assumed from the training data's typical value)"
            elif name in explanation.unseen_categories:
                note = f" (value {explanation.unseen_categories[name]!r} was never seen in training data)"
            elif name in input_values:
                note = f" (input value {self._shown(input_values[name])})"
            if model.kind == "classification":
                toward = model.positive_class if contribution >= 0 else model.negative_class
                effect = f"pushed the prediction toward '{toward}' by {abs(contribution):.3f} (raw score units)"
            else:
                direction = "increased" if contribution >= 0 else "decreased"
                effect = f"{direction} the predicted value by {abs(contribution):.3f} relative to the baseline"
            add("feature", f"Feature '{name}'{note} {effect}.", feature=name)

        outcome_desc = (
            f"probability {explanation.probability:.3f} of '{model.positive_class}'"
            if explanation.probability is not None
            else f"predicted value {explanation.prediction:.3f}"
        )
        add(
            "baseline",
            f"The model's baseline raw score (before any input-specific feature is applied) is "
            f"{explanation.baseline:.3f}. With this input's features applied, the final raw score is "
            f"{explanation.full_output:.3f}, corresponding to {outcome_desc} for target "
            f"'{model.target_column}'.",
        )
        if model.baseline_accuracy is not None:
            quality = (
                f"a training-set accuracy of {model.metric_value:.3f} (always guessing the most common outcome "
                f"would score {model.baseline_accuracy:.3f})"
            )
        else:
            quality = f"a training-set {model.metric_name} of {model.metric_value:.3f}"
        ignored = (
            f" The column(s) {', '.join(repr(c) for c in model.ignored_columns)} were left out as identifiers."
            if model.ignored_columns
            else ""
        )
        add(
            "fit",
            f"This model was fit on {model.train_row_count} historical rows from {doc['filename']!r} and has "
            f"{quality}. This is an in-sample fit metric, not held-out validation accuracy -- treat a low "
            f"value as a sign the prediction and its explanation should not be trusted heavily.{ignored}",
        )
        return passages

    def _template_answer(
        self,
        model: TrainedModel,
        explanation: PredictionExplanation,
        passages: list[dict],
        input_values: dict,
        doc: dict,
    ) -> tuple[str, dict]:
        """A plain-language answer assembled ONLY from the computed values.

        Used when no LLM can write (or verify) the narrative. Every number and
        direction below is copied from `explanation`/`model`, and every
        sentence cites the passage that states it, so it is grounded by
        construction -- there is no model in the loop that could misstate it."""
        index_of = {p["feature"]: i + 1 for i, p in enumerate(passages) if p["kind"] == "feature"}
        verdict_i = 1
        fit_i = len(passages)
        claims: list[dict] = []

        def claim(text: str, *indices: int) -> str:
            claims.append({"claim": text[:500], "supported": True, "citation_indices": sorted(set(indices))})
            return text + "".join(f" [{i}]" for i in sorted(set(indices)))

        sentences: list[str] = []
        target = model.target_column
        if explanation.probability is not None:
            p_pos = explanation.probability
            p_pred = p_pos if explanation.prediction == model.positive_class else 1.0 - p_pos
            sentences.append(
                claim(
                    f"The model predicts {target} = {explanation.prediction} for this case "
                    f"(about {p_pred * 100:.0f}% probability; '{model.positive_class}' is the outcome being "
                    f"predicted, '{model.negative_class}' its opposite).",
                    verdict_i,
                )
            )
        else:
            sentences.append(claim(f"The model predicts {target} \u2248 {explanation.prediction:,.3f} for this case.", verdict_i))

        ranked = [
            (name, c) for name, c in sorted(explanation.contributions.items(), key=lambda kv: abs(kv[1]), reverse=True)
            if abs(c) >= 0.005 and name not in explanation.assumed_features
        ][:3]
        drivers = []
        for name, contribution in ranked:
            shown = f"{name} = {self._shown(input_values[name])}" if name in input_values else name
            if model.kind == "classification":
                toward = model.positive_class if contribution >= 0 else model.negative_class
                drivers.append(f"{shown} pushed toward '{toward}' ({contribution:+.2f})")
            else:
                drivers.append(f"{shown} {'raised' if contribution >= 0 else 'lowered'} it ({contribution:+.2f})")
        if drivers:
            sentences.append(
                claim(
                    "Biggest drivers: " + "; ".join(drivers) + ".",
                    *[index_of[name] for name, _ in ranked],
                )
            )

        assumed = [n for n in explanation.assumed_features if n in index_of]
        if assumed:
            sentences.append(
                claim(
                    "Not usable from the question, so set to the typical training value: " + ", ".join(assumed) + ".",
                    *[index_of[n] for n in assumed],
                )
            )
        for name, value in explanation.unseen_categories.items():
            if name in index_of:
                sentences.append(claim(f"{name} = {value!r} never appears in the training data, so it added nothing.", index_of[name]))

        if model.baseline_accuracy is not None:
            fit = (
                f"The model was fit on {model.train_row_count} rows of {doc['filename']} and gets "
                f"{model.metric_value * 100:.0f}% of those same rows right (always guessing the most common "
                f"outcome would get {model.baseline_accuracy * 100:.0f}%)."
            )
            weak = model.metric_value <= model.baseline_accuracy + 0.02
        else:
            fit = (
                f"The model was fit on {model.train_row_count} rows of {doc['filename']} with an in-sample "
                f"{model.metric_name} of {model.metric_value:.2f}."
            )
            weak = model.metric_value < 0.3
        fit += " This is measured on the training data itself, not on held-out rows, so treat the prediction as a guide, not a guarantee."
        if weak:
            fit += " The model is barely better than a trivial guess here, so this is weak evidence."
        sentences.append(claim(fit, fit_i))

        answer = " ".join(sentences)
        return answer, {
            "grounded": True,
            "relevant": True,
            "score": 1.0,
            "reason": "answer was assembled directly from the computed model output (no LLM narrative involved)",
            "claims": claims,
            "claim_coverage": 1.0,
        }

    def _degraded(self, message: str, trace: list[dict], model_calls: list[dict]) -> dict:
        return {
            "answer": message,
            "citations": [],
            "trace": trace,
            "grounded": False,
            "relevant": False,
            "groundedness_score": 0.0,
            "critic_reason": "predictive modeling path could not produce a verified result",
            "claims": [],
            "claim_coverage": 0.0,
            "query_variants": [],
            "model_calls": model_calls,
            "correction_count": 0,
            "cache_hit": False,
            "arbitration": {"ran": False, "reason": "no verified result to arbitrate", "contradictions": []},
            "confidence": calibrate(cited_docs=None, groundedness_score=0.0, retrieval_quality_override=1.0).as_dict(),
        }
