from app.api.routes_chat import CORRECTION_NODES, count_corrections

PLAIN_RUN = [
    {"node": "retrieve", "detail": "3 fused candidates from 3 query variants"},
    {"node": "grade_documents", "detail": "3/3 passages passed relevance grading"},
    {"node": "generate", "detail": "draft 1 created from 3 passages"},
    {"node": "grade_answer", "detail": "grounded=True relevant=True score=0.97 claim_coverage=1.00"},
]


def test_a_run_with_no_corrections_counts_zero():
    assert count_corrections(PLAIN_RUN) == 0


def test_repaired_answer_counts_as_one_correction():
    trace = PLAIN_RUN[:4] + [
        {"node": "repair_answer", "detail": "repaired draft 2 using claim-level validator feedback"},
        {"node": "grade_answer", "detail": "grounded=True relevant=True score=0.97 claim_coverage=1.00"},
    ]

    assert count_corrections(trace) == 1


def test_query_rewrite_and_repair_both_count():
    trace = [
        {"node": "retrieve", "detail": "2 fused candidates"},
        {"node": "grade_documents", "detail": "0/2 passages passed relevance grading"},
        {"node": "transform_query", "detail": "rewrote query for evidence recovery"},
        {"node": "retrieve", "detail": "2 fused candidates"},
        {"node": "repair_answer", "detail": "repaired draft 2"},
    ]

    assert count_corrections(trace) == 2


def test_sql_and_prediction_retries_count():
    trace = [
        {"node": "sql_execute", "detail": "0 row(s) returned"},
        {"node": "sql_repair", "detail": "attempt 1 failed"},
        {"node": "predict_repair", "detail": "repaired draft"},
    ]

    assert count_corrections(trace) == 2


def test_missing_or_malformed_traces_count_zero():
    assert count_corrections(None) == 0
    assert count_corrections([]) == 0
    assert count_corrections(["retrieve", None, {"detail": "no node"}]) == 0


def test_only_the_documented_nodes_are_corrections():
    assert CORRECTION_NODES == {"transform_query", "repair_answer", "sql_repair", "predict_repair"}
