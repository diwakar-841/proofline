"""Calibrated confidence: a single, documented combination of signals the
raw groundedness score alone doesn't capture -- retrieval quality,
verifier agreement, source freshness, and model-fit quality.

`groundedness_score` (see agents/grader.py) already answers one narrow
question -- "did the critic model say the claims are supported" -- and
stays the value `settings.min_groundedness_score` gates on, unchanged, so
nothing about the existing pass/fail behavior moves. `confidence` here is
a second, complementary figure surfaced alongside it: how much the
*process* that produced the answer deserves trust, independent of
whether the critic happened to approve this particular draft.

Every component is in [0, 1] and reported individually (`as_dict()`) so a
low overall confidence can be explained ("verifiers disagreed") rather
than handed to the user as one opaque number.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from app.config import settings


@dataclass
class ConfidenceBreakdown:
    retrieval_quality: float
    verifier_agreement: float
    source_freshness: float
    model_fit_quality: float
    overall: float
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "retrieval_quality": round(self.retrieval_quality, 3),
            "verifier_agreement": round(self.verifier_agreement, 3),
            "source_freshness": round(self.source_freshness, 3),
            "model_fit_quality": round(self.model_fit_quality, 3),
            "overall": round(self.overall, 3),
            "notes": self.notes,
        }


def _retrieval_quality(cited_docs: list[dict]) -> float:
    """Mean of each cited passage's own retrieval score -- the rerank
    cross-encoder score when reranking ran, falling back to the fusion
    (RRF) score or the raw similarity score otherwise (see
    rag/reranker.py / rag/vector_store.py). An empty citation list (an
    answer grounded on nothing) is the worst case, 0.0 -- deliberately
    NOT the conventional "empty set" 1.0 that metrics.py's
    citation_precision_recall uses for an unrelated reason: an
    unsupported answer must never read as confident.
    """
    if not cited_docs:
        return 0.0
    scores = [doc.get("rerank_score", doc.get("fusion_score", doc.get("score", 0.0))) or 0.0 for doc in cited_docs]
    return max(0.0, min(1.0, sum(scores) / len(scores)))


def _source_freshness(cited_docs: list[dict]) -> float:
    """Exponential decay from each cited chunk's `ingested_at` (set once,
    at ingestion time -- see evidence/registry.py's stamp_vector_payload)
    to now, with a long default half-life
    (`settings.confidence_freshness_half_life_days`) so ordinary
    documents don't read as "stale" just for being a few weeks old --
    this rewards genuinely fresh evidence over genuinely old evidence,
    not "uploaded this morning" over "uploaded yesterday". Chunks with no
    `ingested_at` (structured/model evidence, which has no vector-store
    ingestion timestamp, or a chunk ingested before this field existed)
    are treated as neutral (1.0) rather than penalized for metadata that
    was never collected.
    """
    timestamps = [doc.get("ingested_at") for doc in cited_docs if doc.get("ingested_at")]
    if not timestamps:
        return 1.0
    half_life_seconds = max(settings.confidence_freshness_half_life_days, 0.01) * 86400
    now = time.time()
    scores = [0.5 ** (max(0.0, now - ts) / half_life_seconds) for ts in timestamps]
    return sum(scores) / len(scores)


def _verifier_agreement(arbitration: dict | None) -> float:
    """1.0 when no independent second verifier ran (nothing to disagree
    with -- see agents/arbiter.py's documented no-op case), or
    `1 - score_spread` between the primary grading pass and an
    independent, differently-provider-routed second pass when one
    actually ran. A wide spread between two independently-configured
    models grading the same answer is exactly the "worth a second look"
    signal a single grader's self-reported score can never produce on
    its own.
    """
    if not arbitration or not arbitration.get("ran"):
        return 1.0
    spread = float(arbitration.get("score_spread", 0.0))
    return max(0.0, 1.0 - spread)


def calibrate(
    *,
    cited_docs: list[dict] | None,
    groundedness_score: float,
    arbitration: dict | None = None,
    model_fit_quality: float | None = None,
    retrieval_quality_override: float | None = None,
) -> ConfidenceBreakdown:
    """Combine the four signals into one overall confidence in [0, 1].

    `retrieval_quality_override` is for evidence sources with no
    similarity-search retrieval step at all -- a structured SQL result
    (agents/structured_query.py) or a predictive model's computed
    explanation (agents/predict_agent.py) are exact by construction, not
    a fuzzy top-k match, so "retrieval quality" isn't a meaningful
    question for them; callers on those paths pass 1.0 explicitly rather
    than have the default (0.0 for an empty `cited_docs`, since those
    paths don't populate the vector-search `docs` list at all)
    misrepresent an exact answer as poorly retrieved.

    `model_fit_quality` is only meaningful for the predictive-modeling
    path, which already computes a fit metric against a naive baseline
    (rag/model_store.py's TrainedModel.metric_value/baseline_accuracy) --
    every other route has no "model" being fit, so it defaults to a
    neutral 1.0 (component not applicable, not penalized).

    The overall score never exceeds `groundedness_score`: confidence is a
    discount applied on top of what the grader already certified, not an
    independent score that could rate an answer the grader rejected as
    more trustworthy than the grader's own verdict.
    """
    retrieval_quality = (
        retrieval_quality_override if retrieval_quality_override is not None else _retrieval_quality(cited_docs or [])
    )
    freshness = _source_freshness(cited_docs or [])
    agreement = _verifier_agreement(arbitration)
    fit = 1.0 if model_fit_quality is None else max(0.0, min(1.0, model_fit_quality))

    notes: list[str] = []
    if retrieval_quality_override is None and retrieval_quality < 0.5:
        notes.append("retrieved evidence had a low relevance/rerank score")
    if agreement < 0.8:
        notes.append("independent verifiers disagreed on this answer's groundedness")
    if cited_docs and freshness < 0.5:
        notes.append("cited evidence is old relative to the configured freshness half-life")
    if model_fit_quality is not None and fit < 0.5:
        notes.append("the underlying predictive model's fit was weak relative to a naive baseline")

    combined = max(0.0, min(1.0, retrieval_quality * agreement * freshness * fit))
    overall = min(combined, max(0.0, min(1.0, groundedness_score)))
    return ConfidenceBreakdown(
        retrieval_quality=retrieval_quality,
        verifier_agreement=agreement,
        source_freshness=freshness,
        model_fit_quality=fit,
        overall=overall,
        notes=notes,
    )
