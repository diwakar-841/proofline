"""Wiring tests for the prediction route of /ws/chat.

Regression: the chat UI talks to this websocket, and it used to call only
orchestrator.try_structured() -- so a "will a customer with these attributes
churn" question never reached the predictive-modeling path (which only the
REST endpoint used) and fell through to text-RAG. Same style as
test_websocket.py: no DB, no real socket, no LLM.
"""
from unittest.mock import patch

from app.api import websocket as ws_module


def test_prediction_is_tried_before_sql_and_wins_when_it_answers():
    predicted = {"answer": "predicted", "trace": [{"node": "predict_route", "detail": "x"}], "predicted_outcome": {}}
    with patch.object(ws_module.orchestrator, "try_predict", return_value=predicted) as predict, patch.object(
        ws_module.orchestrator, "try_structured"
    ) as structured:
        result = ws_module._try_tabular("will this customer churn?", [{"id": "d", "filename": "f.csv", "table_name": "t"}])
    assert result is predicted
    predict.assert_called_once()
    structured.assert_not_called()


def test_falls_through_to_sql_when_predict_declines():
    sql_state = {"answer": "42", "trace": [{"node": "structured_route", "detail": "x"}], "structured_sql": "SELECT 1"}
    with patch.object(ws_module.orchestrator, "try_predict", return_value=None), patch.object(
        ws_module.orchestrator, "try_structured", return_value=sql_state
    ) as structured:
        result = ws_module._try_tabular("average income?", [{"id": "d"}])
    assert result is sql_state
    structured.assert_called_once()


def test_falls_through_to_text_rag_when_neither_route_applies():
    with patch.object(ws_module.orchestrator, "try_predict", return_value=None), patch.object(
        ws_module.orchestrator, "try_structured", return_value=None
    ):
        assert ws_module._try_tabular("what does the policy say?", [{"id": "d"}]) is None


def test_route_label_distinguishes_prediction_sql_and_text_rag():
    assert ws_module._route_of({"predicted_outcome": {}, "trace": []}) == "predictive_model"
    # a degraded prediction (no predicted_outcome) is still the prediction route
    assert ws_module._route_of({"trace": [{"node": "predict_route", "detail": ""}]}) == "predictive_model"
    assert ws_module._route_of({"structured_sql": "SELECT 1", "trace": [{"node": "structured_route"}]}) == "structured_sql"
    assert ws_module._route_of({"trace": [{"node": "retrieve", "detail": ""}]}) == "text_rag"
    assert ws_module._route_of({"trace": []}) == "text_rag"
