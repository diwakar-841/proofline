"""Metrics for app/evaluation/eval_runner.py, computed directly from this
app's own pipeline output (app/graph/pipeline.py's final_state) rather than
proxied through a separately-scored external framework like ragas -- see
ragas_eval.py for those complementary, LLM-judged metrics.
"""
from __future__ import annotations


def citation_precision_recall(claims: list[dict]) -> dict:
    """`claims` is app/agents/grader.py's grade_answer() output: one dict
    per claim in the drafted answer, each with `supported` (bool) and
    `citation_indices` (list, into the cited_docs the claim points at).

    precision: of the claims that cite something, how many of those
    citations were actually judged to support the claim -- a low precision
    means the model is citing sources that don't back up what it says.
    recall: of the claims judged supported by the retrieved context, how
    many actually carry a citation the reader can verify -- a low recall
    means the model is asserting grounded-sounding claims without pointing
    at the evidence, which looks fine to a grounding check but is still
    bad for an end user trying to verify the answer.
    Both default to 1.0 on an empty input (no claims -> nothing ungrounded
    to be wrong about), matching how an empty-set precision/recall is
    conventionally treated rather than reporting a misleading 0.0.
    """
    cited = [c for c in claims if c.get("citation_indices")]
    supported = [c for c in claims if c.get("supported")]
    supported_and_cited = [c for c in claims if c.get("supported") and c.get("citation_indices")]
    precision = (len(supported_and_cited) / len(cited)) if cited else 1.0
    recall = (len(supported_and_cited) / len(supported)) if supported else 1.0
    return {"precision": precision, "recall": recall, "num_claims": len(claims)}


def retrieval_hit_rate(retrieved_sources: list[str], relevant_sources: list[str]) -> float:
    """1.0 if at least one of the eval case's known-relevant sources was
    retrieved at all (regardless of rank), else 0.0. `relevant_sources`
    comes from eval_dataset.json's optional per-case field -- see that
    file's comment for how to populate it. An empty `relevant_sources`
    (not yet annotated) returns 1.0 (trivially satisfied) rather than 0.0,
    so unannotated cases don't silently drag the aggregate down; the eval
    runner only includes this metric in the aggregate for cases that
    actually specify relevant_sources.
    """
    if not relevant_sources:
        return 1.0
    return 1.0 if any(source in retrieved_sources for source in relevant_sources) else 0.0


def retrieval_mrr(retrieved_sources: list[str], relevant_sources: list[str]) -> float:
    """Reciprocal rank of the first relevant source in the retrieved list
    (1.0 if it's first, 0.5 if second, ...), 0.0 if none of the relevant
    sources were retrieved at all. Rewards ranking the right evidence
    *higher*, which a bare hit-rate can't distinguish (a relevant source
    buried at position 20 counts the same as position 1)."""
    if not relevant_sources:
        return 1.0
    for rank, source in enumerate(retrieved_sources, start=1):
        if source in relevant_sources:
            return 1.0 / rank
    return 0.0


def evidence_coverage(claims: list[dict]) -> float:
    """Fraction of *cited* claims (those with at least one citation index)
    whose citations actually resolved to a durable evidence_id (see
    evidence/registry.py's attach_evidence_ids) rather than just a
    positional index into this turn's docs list -- the evidence-plane
    counterpart to citation_precision_recall above. A low value means
    claims are pointing at citations that don't resolve to anything
    stable (an ingestion that predates evidence_ids, or a hallucinated
    out-of-range citation index), which is exactly what a "versioned
    evidence plane" is meant to prevent. Empty/uncited input returns 1.0,
    matching citation_precision_recall's empty-set convention -- nothing
    cited means nothing uncovered.
    """
    cited = [c for c in claims if c.get("citation_indices")]
    if not cited:
        return 1.0
    resolved = [c for c in cited if c.get("evidence_ids")]
    return len(resolved) / len(cited)


def provider_disagreement(scores_by_provider: dict[str, float]) -> dict:
    """Given {provider_name: groundedness_score} for the *same* question
    (one score per configured LLM provider that answered it), reports how
    much they disagree. A wide spread on a question every provider should
    find equally (un)groundable is worth a human look even when every
    individual score, taken alone, looks acceptable -- it's a signal
    silent per-provider averages can't surface. Needs >=2 providers to say
    anything; with fewer, spread is reported as 0.0 (nothing to compare).
    """
    values = list(scores_by_provider.values())
    if len(values) < 2:
        return {"spread": 0.0, "mean": values[0] if values else 0.0, "by_provider": dict(scores_by_provider)}
    mean = sum(values) / len(values)
    return {"spread": max(values) - min(values), "mean": mean, "by_provider": dict(scores_by_provider)}
