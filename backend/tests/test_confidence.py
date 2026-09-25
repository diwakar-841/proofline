"""Unit tests for app/evaluation/confidence.py -- pure functions over
hand-built docs/arbitration dicts, no live services."""
import time

from app.evaluation import confidence as confidence_module


def test_confidence_never_exceeds_groundedness_score():
    breakdown = confidence_module.calibrate(
        cited_docs=[{"rerank_score": 1.0, "ingested_at": time.time()}],
        groundedness_score=0.4,
    )
    assert breakdown.overall <= 0.4


def test_empty_cited_docs_yields_zero_retrieval_quality_and_zero_confidence():
    breakdown = confidence_module.calibrate(cited_docs=[], groundedness_score=1.0)
    assert breakdown.retrieval_quality == 0.0
    assert breakdown.overall == 0.0


def test_retrieval_quality_override_is_used_for_deterministic_evidence():
    """Structured SQL / predictive-model evidence has no similarity-search
    retrieval step at all -- see agents/structured_query.py and
    agents/predict_agent.py, both of which pass cited_docs=None."""
    breakdown = confidence_module.calibrate(
        cited_docs=None, groundedness_score=1.0, retrieval_quality_override=1.0
    )
    assert breakdown.retrieval_quality == 1.0
    assert breakdown.overall == 1.0
    assert "retrieved evidence had a low relevance/rerank score" not in breakdown.notes


def test_verifier_agreement_is_full_when_arbitration_did_not_run():
    breakdown = confidence_module.calibrate(
        cited_docs=[{"rerank_score": 1.0}],
        groundedness_score=1.0,
        arbitration={"ran": False},
    )
    assert breakdown.verifier_agreement == 1.0


def test_verifier_agreement_drops_with_score_spread():
    breakdown = confidence_module.calibrate(
        cited_docs=[{"rerank_score": 1.0}],
        groundedness_score=1.0,
        arbitration={"ran": True, "score_spread": 0.6},
    )
    assert breakdown.verifier_agreement == 0.4
    assert any("disagreed" in note for note in breakdown.notes)


def test_source_freshness_decays_for_old_evidence():
    original = confidence_module.settings.confidence_freshness_half_life_days
    confidence_module.settings.confidence_freshness_half_life_days = 10
    try:
        old_docs = [{"rerank_score": 1.0, "ingested_at": time.time() - 10 * 86400}]
        fresh_docs = [{"rerank_score": 1.0, "ingested_at": time.time()}]
        old_breakdown = confidence_module.calibrate(cited_docs=old_docs, groundedness_score=1.0)
        fresh_breakdown = confidence_module.calibrate(cited_docs=fresh_docs, groundedness_score=1.0)
        assert old_breakdown.source_freshness < fresh_breakdown.source_freshness
        assert abs(old_breakdown.source_freshness - 0.5) < 0.05
    finally:
        confidence_module.settings.confidence_freshness_half_life_days = original


def test_missing_ingested_at_is_treated_as_neutral_freshness():
    breakdown = confidence_module.calibrate(cited_docs=[{"rerank_score": 1.0}], groundedness_score=1.0)
    assert breakdown.source_freshness == 1.0


def test_model_fit_quality_defaults_to_neutral_when_not_applicable():
    breakdown = confidence_module.calibrate(cited_docs=None, groundedness_score=1.0, retrieval_quality_override=1.0)
    assert breakdown.model_fit_quality == 1.0


def test_weak_model_fit_quality_lowers_overall_confidence_and_adds_a_note():
    breakdown = confidence_module.calibrate(
        cited_docs=None, groundedness_score=1.0, retrieval_quality_override=1.0, model_fit_quality=0.1
    )
    assert breakdown.overall < 1.0
    assert any("predictive model's fit was weak" in note for note in breakdown.notes)
