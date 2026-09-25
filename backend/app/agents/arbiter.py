"""Independent-provider grading arbitration and cross-claim contradiction
checking for the self-correcting RAG pipeline (see graph/pipeline.py's
docstring for the two existing correction loops this sits alongside).

Two related but separate jobs live here, both feeding
evaluation/confidence.py's verifier-agreement component and a turn's
`arbitration` trace entry, so a human reviewing a run can see *that* a
second, independently-routed model checked the first one's verdict, not
just what the first one said:

1. `verify_independently()`: GraderAgent.grade_answer (see
   agents/grader.py) already runs once, using whichever single provider
   `settings.validator_provider` or `settings.critic_provider` resolves
   to for this request. When the two settings actually name *different*
   providers, this runs the same grading prompt a second time against
   the other one and reports how much their groundedness scores
   disagree -- the whole point of configuring two distinct roles in the
   first place (see agents/llm.py's `_providers` docstring). With no
   second, genuinely independent provider configured, there is nothing
   to check against, so this is a documented no-op (`ran: False`) rather
   than a second call to the same model pretending to be independent --
   and, by construction, a zero-extra-cost no-op for the common single-
   provider deployment this project defaults to.

2. `find_contradictions()`: a cheap, bounded check over the claims
   GraderAgent.grade_answer already decomposed the answer into --
   flags pairs of claims that cite overlapping evidence yet were marked
   with opposite `supported` verdicts. This costs zero extra model
   calls and is a structural cross-check on the grader's own output, not
   a new judgment call, so it always runs.
"""
from __future__ import annotations

from itertools import combinations

from app.agents.grader import ANSWER_GRADE_SYSTEM
from app.agents.llm import call_json, last_model_call
from app.config import settings

# Bounds find_contradictions' output so a pathological answer with dozens
# of claims can't produce an unbounded report; this is a diagnostic aid; a
# handful of examples make the point as well as an exhaustive list would.
_MAX_CONTRADICTION_PAIRS = 5


def _other_provider(primary_role: str) -> str | None:
    """The provider the *other* grading role points at, or None when
    there isn't a genuinely independent one to compare against (either
    role is left on "auto"/unset, or both happen to name the same
    provider). See agents/llm.py's ModelRouter._providers for how these
    settings resolve to an actual provider at call time.
    """
    critic, validator = settings.critic_provider, settings.validator_provider
    if not critic or not validator or critic == validator:
        return None
    return validator if primary_role == "critic" else critic


def verify_independently(
    query: str, docs: list[dict], answer: str, primary_score: float, primary_role: str
) -> tuple[dict, list[dict]]:
    """Run the same answer-grading prompt a second time against the
    provider the *other* grading role points at, when one is actually
    configured and different from the provider the primary grading pass
    used. Returns (arbitration_dict, model_calls); arbitration_dict["ran"]
    is False, with no model call made, whenever there's no independently-
    configured second provider, no evidence to check, or the second call
    itself fails -- arbitration is an optional extra confidence input,
    never a gate the turn can fail on.
    """
    other_role = "validator" if primary_role == "critic" else "critic"
    if _other_provider(primary_role) is None or not docs or not answer.strip():
        return {"ran": False, "reason": "no independently-configured second provider", "contradictions": []}, []
    context = "\n\n".join(f"[{i + 1}] {d.get('text') or '[image]'}" for i, d in enumerate(docs))
    try:
        result = call_json(
            ANSWER_GRADE_SYSTEM,
            f"Question: {query}\n\nContext:\n{context}\n\nDrafted answer:\n{answer}",
            max_tokens=1200,
            role=other_role,
        )
        model_calls = [{"role": f"arbiter_{other_role}", **last_model_call()}]
        secondary_score = max(0.0, min(1.0, float(result.get("score", 0.0))))
        spread = abs(primary_score - secondary_score)
        return {
            "ran": True,
            "primary_role": primary_role,
            "secondary_role": other_role,
            "primary_score": round(primary_score, 3),
            "secondary_score": round(secondary_score, 3),
            "score_spread": round(spread, 3),
            "secondary_grounded": bool(result.get("grounded")),
        }, model_calls
    except Exception:
        return {"ran": False, "reason": "independent verification call failed", "contradictions": []}, []


def find_contradictions(claims: list[dict]) -> list[dict]:
    """Pairs of claims that cite at least one shared evidence/citation
    index but disagree on `supported` -- the same piece of evidence
    can't simultaneously back one claim and fail to back a directly
    conflicting one graded in the same pass. Bounded to the first
    `_MAX_CONTRADICTION_PAIRS` overlapping pairs found.
    """
    contradictions: list[dict] = []
    for claim_a, claim_b in combinations(claims, 2):
        shared = set(claim_a.get("citation_indices") or []) & set(claim_b.get("citation_indices") or [])
        if shared and bool(claim_a.get("supported")) != bool(claim_b.get("supported")):
            contradictions.append(
                {
                    "claim_a": str(claim_a.get("claim", ""))[:200],
                    "claim_b": str(claim_b.get("claim", ""))[:200],
                    "shared_citation_indices": sorted(shared),
                }
            )
            if len(contradictions) >= _MAX_CONTRADICTION_PAIRS:
                break
    return contradictions


def arbitrate(query: str, docs: list[dict], answer: str, grade: dict, primary_role: str) -> tuple[dict, list[dict]]:
    """Combine both checks above into the single `arbitration` dict
    persisted/returned alongside a turn (see graph/pipeline.py's
    grade_answer_node and agents/orchestrator.py). Never raises: a
    failure in either check degrades to "nothing extra to report" rather
    than failing the turn -- arbitration is a confidence *input*, not
    something the pipeline blocks on.
    """
    if not settings.enable_arbitration:
        return {"ran": False, "reason": "arbitration disabled", "contradictions": []}, []
    independent, model_calls = verify_independently(query, docs, answer, grade.get("score", 0.0), primary_role)
    contradictions = find_contradictions(grade.get("claims") or [])
    return {**independent, "contradictions": contradictions}, model_calls
