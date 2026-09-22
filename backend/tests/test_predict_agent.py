"""Tests for PredictAgent (agents/predict_agent.py).

Unlike test_agents.py, which mocks the LLM at every call, most of these
tests mock ONLY the three LLM touchpoints (the predict-router call, the
target/input parser call, and the writer/grader calls inherited from
WriterAgent/GraderAgent) and let everything else run for real: a real
StructuredStore backed by a temp SQLite file, real CSV ingestion, and
real model fitting/explanation via rag/model_store.py. The numeric core
is exactly the part that must never be allowed to drift from "actually
computed" to "plausible-sounding", so it's the part these tests exercise
for real rather than mocking away.
"""
from unittest.mock import patch

import app.rag.model_store as model_store
import app.rag.structured_store as structured_store
from app.agents.predict_agent import PredictAgent
from app.config import settings


def setup_function(_):
    # Both are module-level singletons (see their get_*_store() docstrings)
    # shared across the whole test process -- reset them so one test's
    # trained models/tables can't leak into another's.
    structured_store._store = None
    model_store._store = None


def _seed_churn_table(tmp_path) -> dict:
    """Registers a small synthetic churn CSV and returns a structured_docs
    entry shaped the way orchestrator.structured_documents() produces it."""
    settings.structured_db_path = str(tmp_path / "structured.sqlite3")
    store = structured_store.get_structured_store()
    rows = ["tenure_months,contract,monthly_charges,churn"]
    # Deliberately correlated so the model has something real to learn:
    # short tenure + month-to-month -> churn=yes more often.
    for i in range(60):
        tenure = 1 + (i % 6)  # 1..6
        contract = "month-to-month"
        churn = "yes" if tenure <= 3 else "no"
        rows.append(f"{tenure},{contract},{60 + i},{churn}")
    for i in range(60):
        tenure = 24 + (i % 36)  # 24..59
        contract = "annual"
        churn = "no"
        rows.append(f"{tenure},{contract},{60 + i},{churn}")
    csv_bytes = "\n".join(rows).encode()
    schema = store.register_csv(csv_bytes, document_id="doc-churn-1")
    return {"id": "doc-churn-1", "filename": "churn_history.csv", "table_name": schema["table"]}


def test_applicable_routes_prediction_style_questions(tmp_path):
    doc = _seed_churn_table(tmp_path)
    agent = PredictAgent()
    with patch("app.agents.predict_agent.call_json", return_value={"use_predict": True, "reason": "new hypothetical case"}):
        use_predict, calls = agent.applicable(
            "Will a customer with 2 months tenure on a month-to-month plan churn?", [doc]
        )
    assert use_predict is True
    assert len(calls) == 1
    assert calls[0]["role"] == "predict_router"


def test_applicable_declines_aggregate_questions(tmp_path):
    doc = _seed_churn_table(tmp_path)
    agent = PredictAgent()
    with patch("app.agents.predict_agent.call_json", return_value={"use_predict": False, "reason": "asks for an existing average"}):
        use_predict, _ = agent.applicable("What is the average monthly charge across all customers?", [doc])
    assert use_predict is False


def test_run_produces_a_grounded_explanation_citing_real_contributions(tmp_path):
    doc = _seed_churn_table(tmp_path)
    agent = PredictAgent()

    parse_response = {
        "target_column": "churn",
        "input": {"tenure_months": 1, "contract": "month-to-month"},
    }
    # A cooperative writer/grader: the writer cites the passages it was
    # given, and the grader (mocked here, same as test_agents.py's style)
    # confirms they're grounded. What's NOT mocked is whether those
    # passages contain real numbers -- rag/model_store.explain() computed
    # those for real, from the real model fit on the real seeded rows
    # above.
    def fake_call_json(system, user, **kwargs):
        if "target_column" in system:  # PARSE_SYSTEM
            return parse_response
        if "fact-checker" in system:  # ANSWER_GRADE_SYSTEM (grader.py)
            return {
                "grounded": True,
                "relevant": True,
                "score": 0.95,
                "reason": "every claim traces to a numbered passage",
                "claims": [
                    {"claim": "short tenure raises churn risk", "supported": True, "citation_indices": [1]},
                ],
            }
        raise AssertionError(f"unexpected call_json system prompt: {system[:50]}")

    with patch("app.agents.predict_agent.call_json", side_effect=fake_call_json), patch(
        "app.agents.grader.call_json", side_effect=fake_call_json
    ), patch(
        "app.agents.writer.call_text",
        return_value="This customer is predicted to churn, driven mainly by the short 1-month tenure [1].",
    ):
        result = agent.run(
            "Will a customer with 1 month tenure on a month-to-month plan churn?", [doc]
        )

    assert result["grounded"] is True
    assert result["predicted_outcome"]["target_column"] == "churn"
    # The model was trained on data where short tenure -> churn=yes, so a
    # 2-month-tenure input should predict "yes" -- this is the real model's
    # real output, not something the mocked LLM said.
    assert result["predicted_outcome"]["value"] == "yes"
    assert result["predicted_outcome"]["training_rows"] == 120
    assert len(result["citations"]) >= 1
    assert "[1]" in result["answer"]


def test_run_degrades_when_too_few_rows(tmp_path):
    settings.structured_db_path = str(tmp_path / "structured.sqlite3")
    store = structured_store.get_structured_store()
    schema = store.register_csv(b"x,y\n1,2\n3,4\n", document_id="doc-tiny")
    doc = {"id": "doc-tiny", "filename": "tiny.csv", "table_name": schema["table"]}

    agent = PredictAgent()
    with patch("app.agents.predict_agent.call_json", return_value={"target_column": "y", "input": {"x": 5}}):
        result = agent.run("What would y be for x=5?", [doc])

    assert result["grounded"] is False
    assert "not enough data" in result["answer"]


def test_run_degrades_on_unparseable_target(tmp_path):
    doc = _seed_churn_table(tmp_path)
    agent = PredictAgent()
    with patch("app.agents.predict_agent.call_json", return_value={"target_column": "not_a_real_column", "input": {}}):
        result = agent.run("Will this happen?", [doc])
    assert result["grounded"] is False
    assert "isn't a column" in result["answer"]


# ---------------------------------------------------------------------------
# Regression tests for the "prediction model not working" fix.
#
# Root cause: api/websocket.py (the transport the chat UI uses) never called
# orchestrator.try_predict(), so prediction questions fell through to text-RAG.
# On top of that, the predict path itself depended on two LLM calls before any
# model was fit, treated a 0/1 churn column as *regression*, and could not
# answer at all when the writer LLM was unavailable.
# ---------------------------------------------------------------------------
import random

import pytest

from app.agents.llm import LLMUnavailable

CHURN_QUERY = (
    "Predict whether a new customer will churn or not. Customer details: "
    "Age = 39, Income = 43000, MonthlyUsage = 10, SupportCalls = 7."
)


def _down(*args, **kwargs):
    raise LLMUnavailable("simulated provider outage")


def _all_llms_down():
    """Context managers making every LLM touchpoint the agent has fail."""
    return (
        patch("app.agents.predict_agent.call_json", side_effect=_down),
        patch("app.agents.grader.call_json", side_effect=_down),
        patch("app.agents.writer.call_text", side_effect=_down),
    )


def _seed_numeric_churn_table(tmp_path, label_style="01") -> dict:
    """Churn stored the way real datasets store it (0/1 or Yes/No), with a
    CustomerID column that must NOT be treated as a predictive feature."""
    settings.structured_db_path = str(tmp_path / "structured.sqlite3")
    store = structured_store.get_structured_store()
    rnd = random.Random(7)
    rows = ["CustomerID,Age,Income,MonthlyUsage,SupportCalls,Churn"]
    for i in range(1, 301):
        usage, calls = rnd.randint(1, 50), rnd.randint(0, 10)
        churned = (0.55 * (calls - 5) - 0.09 * (usage - 25) + rnd.gauss(0, 1.0)) > 0
        label = ("1" if churned else "0") if label_style == "01" else ("Yes" if churned else "No")
        rows.append(f"{i},{rnd.randint(18, 70)},{rnd.randint(20000, 120000)},{usage},{calls},{label}")
    schema = store.register_csv("\n".join(rows).encode(), document_id="doc-churn-num")
    return {"id": "doc-churn-num", "filename": "customer_churn_prediction.csv", "table_name": schema["table"]}


def test_column_value_pairs_are_routed_without_any_llm_call(tmp_path):
    doc = _seed_numeric_churn_table(tmp_path)
    agent = PredictAgent()
    with patch("app.agents.predict_agent.call_json", side_effect=_down) as router:
        use_predict, calls = agent.applicable(CHURN_QUERY, [doc])
    assert use_predict is True
    assert calls == []
    router.assert_not_called()


@pytest.mark.parametrize(
    "question",
    [
        "What is the average Income of customers where Age = 39 and SupportCalls = 7?",
        "show rows where Age = 39 and SupportCalls = 7",
    ],
)
def test_aggregate_and_filter_questions_are_not_hijacked(tmp_path, question):
    doc = _seed_numeric_churn_table(tmp_path)
    agent = PredictAgent()
    with patch("app.agents.predict_agent.call_json", return_value={"use_predict": False}) as router:
        use_predict, _ = agent.applicable(question, [doc])
    assert use_predict is False
    assert router.called  # ambiguous phrasing still goes to the LLM router


@pytest.mark.parametrize("label_style,expected_labels", [("01", {"0", "1"}), ("yesno", {"Yes", "No"})])
def test_two_value_churn_column_is_classified_not_regressed(tmp_path, label_style, expected_labels):
    doc = _seed_numeric_churn_table(tmp_path, label_style)
    agent = PredictAgent()
    patches = _all_llms_down()
    with patches[0], patches[1], patches[2]:
        result = agent.run(CHURN_QUERY, [doc])
    outcome = result["predicted_outcome"]
    assert outcome["model_kind"] == "classification"
    assert outcome["model_metric"]["name"] == "accuracy"
    assert outcome["value"] in expected_labels
    assert 0.0 <= outcome["probability"] <= 1.0
    # High support-call count + low usage was built to mean churn.
    assert outcome["value"] in {"1", "Yes"}
    # The id column carries no signal and must not become a feature.
    assert outcome["ignored_columns"] == ["CustomerID"]
    assert outcome["input_values"] == {"Age": 39, "Income": 43000, "MonthlyUsage": 10, "SupportCalls": 7}


def test_prediction_is_answered_from_the_model_when_every_llm_is_down(tmp_path):
    doc = _seed_numeric_churn_table(tmp_path)
    agent = PredictAgent()
    patches = _all_llms_down()
    with patches[0], patches[1], patches[2]:
        result = agent.run(CHURN_QUERY, [doc])
    assert "provider is temporarily unavailable" not in result["answer"]
    assert "Churn = 1" in result["answer"]
    assert "[1]" in result["answer"]
    assert result["grounded"] is True and result["relevant"] is True
    assert result["groundedness_score"] == 1.0
    assert result["predicted_outcome"]["answer_source"] == "template"
    assert len(result["citations"]) >= 3
    # every claim cites a passage that actually exists
    for claim in result["claims"]:
        assert claim["citation_indices"] and all(1 <= i <= len(result["citations"]) for i in claim["citation_indices"])


def test_unverifiable_llm_narrative_is_replaced_by_the_computed_statement(tmp_path):
    doc = _seed_numeric_churn_table(tmp_path)
    agent = PredictAgent()
    ungrounded = {"grounded": False, "relevant": True, "score": 0.2, "reason": "unsupported", "claims": [], "claim_coverage": 0.0}
    with patch("app.agents.predict_agent.call_json", side_effect=_down), patch(
        "app.agents.writer.call_text", return_value="This customer will definitely stay loyal [1]."
    ), patch.object(agent.grader, "grade_answer", return_value=(ungrounded, [])):
        result = agent.run(CHURN_QUERY, [doc])
    assert "loyal" not in result["answer"]
    assert result["predicted_outcome"]["answer_source"] == "template"
    assert result["grounded"] is True


def test_messy_llm_parser_output_is_normalised_and_never_crashes(tmp_path):
    doc = _seed_numeric_churn_table(tmp_path)
    agent = PredictAgent()
    messy = {
        "target_column": "Churn",
        "input": {"age": "39 years", "INCOME": "$43,000", "supportcalls": 7, "monthly usage": None, "bogus": 5},
    }

    def fake_call_json(system, user, **kwargs):
        if "target_column" in system:
            return messy
        raise LLMUnavailable("down")

    with patch("app.agents.predict_agent.call_json", side_effect=fake_call_json), patch(
        "app.agents.grader.call_json", side_effect=_down
    ), patch("app.agents.writer.call_text", side_effect=_down):
        result = agent.run("Would a 39 year old earning $43k who called support 7 times leave?", [doc])
    outcome = result["predicted_outcome"]
    assert set(outcome["input_values"]) == {"Age", "Income", "SupportCalls"}  # case-insensitive match, junk dropped
    assert "MonthlyUsage" in outcome["assumed_features"]  # None -> honestly reported as assumed


def test_probability_reported_is_for_the_predicted_label_not_the_positive_class(tmp_path):
    doc = _seed_numeric_churn_table(tmp_path)
    agent = PredictAgent()
    patches = _all_llms_down()
    with patches[0], patches[1], patches[2]:
        result = agent.run(
            "Predict if a customer will churn: Age = 40, Income = 50000, MonthlyUsage = 48, SupportCalls = 0", [doc]
        )
    outcome = result["predicted_outcome"]
    assert outcome["value"] == "0"
    assert outcome["probability"] < 0.5  # P(churn)
    assert outcome["confidence"] > 0.5  # P(the 'no churn' answer actually given)
    assert f"{outcome['confidence'] * 100:.0f}%" in result["answer"]


def test_outage_with_no_column_value_pairs_gives_a_helpful_message(tmp_path):
    doc = _seed_numeric_churn_table(tmp_path)
    agent = PredictAgent()
    with patch("app.agents.predict_agent.call_json", side_effect=_down):
        result = agent.run("Would a 39 year old who called support 7 times leave?", [doc])
    assert result["grounded"] is False
    assert "ColumnName = value" in result["answer"]


def test_constant_target_column_is_explained_not_modelled(tmp_path):
    settings.structured_db_path = str(tmp_path / "structured.sqlite3")
    store = structured_store.get_structured_store()
    schema = store.register_csv(
        "\n".join(["a,b,c"] + [f"{i},{i * 2},1" for i in range(40)]).encode(), document_id="doc-const"
    )
    doc = {"id": "doc-const", "filename": "const.csv", "table_name": schema["table"]}
    agent = PredictAgent()
    with patch("app.agents.predict_agent.call_json", return_value={"target_column": "c", "input": {"a": 1}}):
        result = agent.run("What will c be if a is 1?", [doc])
    assert result["grounded"] is False
    assert "same value" in result["answer"]


def test_text_labels_pick_the_event_as_the_positive_class():
    rows = [{"Tenure": i % 12 + 1, "Calls": i % 9, "Status": "Churned" if i % 9 > 4 else "Retained"} for i in range(60)]
    model = model_store.train("t", "Status", rows)
    assert (model.positive_class, model.negative_class) == ("Churned", "Retained")
