"""route_of() is shared by the REST endpoint and the websocket so both channels
label a turn identically (they used to disagree for degraded answers)."""
from app.agents.orchestrator import route_of


def test_prediction_is_recognised_even_when_it_degraded_and_has_no_predicted_outcome():
    degraded = {"trace": [{"node": "predict_route", "detail": ""}], "grounded": False}
    assert route_of(degraded, "knowledge_base") == "predictive_model"
    assert route_of(degraded, "hybrid") == "predictive_model"


def test_successful_prediction_is_recognised_from_its_outcome():
    assert route_of({"predicted_outcome": {}, "trace": []}) == "predictive_model"


def test_sql_is_recognised_even_when_the_query_failed_and_no_sql_was_kept():
    degraded = {"trace": [{"node": "structured_route", "detail": ""}], "structured_sql": None}
    assert route_of(degraded) == "structured_sql"


def test_successful_sql_is_recognised_from_the_statement():
    assert route_of({"structured_sql": "SELECT 1", "trace": []}) == "structured_sql"


def test_text_rag_and_hybrid_labels():
    state = {"trace": [{"node": "retrieve", "detail": ""}]}
    assert route_of(state, "knowledge_base") == "text_rag"
    assert route_of(state, "hybrid") == "hybrid_rag"
    assert route_of({"trace": []}) == "text_rag"


def test_general_mode_is_always_general():
    assert route_of({"trace": [{"node": "general"}]}, "general") == "general"
