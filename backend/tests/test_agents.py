"""Unit tests for the grader/writer agents using mocked LLM calls, so the
self-correction *logic* is tested without hitting the real Anthropic API."""
from unittest.mock import patch

from app.agents import grader as grader_module
from app.agents.grader import GraderAgent
from app.agents.writer import WriterAgent


def setup_function(_):
    # grade_documents() is backed by a module-level exact-match cache (see
    # agents/grader.py's `_grade_cache`), shared by every GraderAgent
    # instance and every test in this file -- same reasoning as
    # test_pipeline_cache.py's setup_function for the answer cache. Without
    # clearing it, a test that grades the same (query, passage text) pair
    # another test already graded would get a cache hit instead of
    # exercising its own `call_json` mock.
    if grader_module._grade_cache is not None:
        grader_module._grade_cache.clear()


def test_grade_documents_marks_relevant_and_irrelevant():
    grader = GraderAgent()
    docs = [{"text": "Qdrant is the vector database used here."}, {"text": "Unrelated cooking recipe."}]

    # grade_documents() now grades every passage concurrently (see
    # agents/grader.py), so worker threads can call this mock in either
    # order -- the response must be decided from *which passage* is being
    # graded (its content is in the prompt), not from a shared iterator's
    # call order, or this test would be flaky under thread scheduling.
    def _fake_grade(system, user, **kwargs):
        # Key on the *passage* ("Passage: ...") -- the question text also contains
        # "vector database" and is present in every prompt, so matching on it
        # (as this test used to) marked BOTH passages relevant.
        if "Passage: Qdrant" in user:
            return {"relevant": True, "reason": "mentions the vector database"}
        return {"relevant": False, "reason": "off topic"}

    with patch("app.agents.grader.call_json", side_effect=_fake_grade):
        graded, model_calls = grader.grade_documents("What vector database is used?", docs)

    assert graded[0]["relevant"] is True
    assert graded[1]["relevant"] is False
    # One model call recorded per passage graded, order-independent.
    assert len(model_calls) == 2


def test_grade_documents_fails_open_on_error():
    grader = GraderAgent()
    docs = [{"text": "some text", "rerank_score": 0.7}]
    with patch("app.agents.grader.call_json", side_effect=RuntimeError("api down")):
        graded, model_calls = grader.grade_documents("q", docs)
    assert graded[0]["relevant"] is True  # falls back to rerank_score > 0
    assert model_calls == []  # the failed call contributes no metadata


def test_grade_answer_detects_ungrounded_answer():
    grader = GraderAgent()
    with patch("app.agents.grader.call_json", return_value={"grounded": False, "relevant": True, "reason": "unsupported claim"}):
        result, model_calls = grader.grade_answer("q", [{"text": "context"}], "an answer with a made-up fact")
    assert result["grounded"] is False
    assert len(model_calls) == 1


def test_writer_includes_context_in_prompt():
    writer = WriterAgent()
    docs = [{"text": "Qdrant stores vectors.", "modality": "text", "source": "doc.txt"}]
    with patch("app.agents.writer.call_text", return_value="Qdrant is used [1].") as mocked:
        answer, model_calls = writer.generate("What vector DB is used?", docs)
    assert answer == "Qdrant is used [1]."
    assert len(model_calls) == 1
    prompt_arg = mocked.call_args[0][1]
    assert "Qdrant stores vectors." in prompt_arg
