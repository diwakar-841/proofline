"""Unit tests for the graph's routing decisions -- the logic that decides
whether to regenerate, rewrite the query, repair the answer, or stop. These
are pure functions of the state dict, so they're tested directly without
building or running the actual LangGraph pipeline."""
from app.config import settings
from app.graph.pipeline import route_after_answer_grading, route_after_document_grading


def _doc_state(docs, retrieval_retries=0):
    return {"docs": docs, "retrieval_retries": retrieval_retries}


def test_routes_to_generate_when_at_least_one_doc_is_relevant():
    state = _doc_state([{"relevant": True}, {"relevant": False}])
    assert route_after_document_grading(state) == "generate"


def test_routes_to_transform_query_when_nothing_relevant_and_retries_remain():
    state = _doc_state([{"relevant": False}], retrieval_retries=0)
    assert route_after_document_grading(state) == "transform_query"


def test_falls_back_to_generate_once_retrieval_retries_are_exhausted():
    state = _doc_state([{"relevant": False}], retrieval_retries=settings.max_retrieval_retries)
    assert route_after_document_grading(state) == "generate"


def test_empty_doc_list_is_treated_as_nothing_relevant():
    state = _doc_state([], retrieval_retries=0)
    assert route_after_document_grading(state) == "transform_query"


def _answer_state(*, grounded, relevant, score, generation_retries=0, retrieval_retries=0):
    return {
        "grounded": grounded,
        "relevant": relevant,
        "groundedness_score": score,
        "generation_retries": generation_retries,
        "retrieval_retries": retrieval_retries,
    }


def test_ends_when_answer_is_grounded_relevant_and_above_threshold():
    state = _answer_state(grounded=True, relevant=True, score=settings.min_groundedness_score + 0.05)
    assert route_after_answer_grading(state) == "end"


def test_ends_once_generation_retries_are_exhausted_even_if_unverified():
    state = _answer_state(grounded=False, relevant=True, score=0.2, generation_retries=settings.max_generation_retries)
    assert route_after_answer_grading(state) == "end"


def test_routes_to_transform_query_when_irrelevant_and_retrieval_budget_remains():
    state = _answer_state(grounded=False, relevant=False, score=0.1, retrieval_retries=0)
    assert route_after_answer_grading(state) == "transform_query"


def test_routes_to_repair_answer_when_irrelevant_but_retrieval_budget_exhausted():
    state = _answer_state(grounded=False, relevant=False, score=0.1, retrieval_retries=settings.max_retrieval_retries)
    assert route_after_answer_grading(state) == "repair_answer"


def test_routes_to_repair_answer_when_relevant_but_ungrounded():
    state = _answer_state(grounded=False, relevant=True, score=0.4)
    assert route_after_answer_grading(state) == "repair_answer"


def test_below_threshold_score_is_not_verified_even_if_grounded_and_relevant():
    state = _answer_state(grounded=True, relevant=True, score=settings.min_groundedness_score - 0.01)
    assert route_after_answer_grading(state) == "repair_answer"
