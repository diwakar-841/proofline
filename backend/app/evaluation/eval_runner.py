"""Persistent, regression-gated evaluation runner.

Complements ragas_eval.py (still usable standalone for ragas' own
LLM-judged faithfulness/answer_relevancy/context_precision/context_recall)
with the three things the "evaluation depth" production gap called for and
a single un-persisted script run doesn't give you:

  1. A persistent run history (app/evaluation/results/*.json,
     .../latest.json) instead of a number printed to stdout and lost --
     so a regression can be caught by comparing runs, not by someone's
     memory of what the last number was.
  2. Citation precision/recall and retrieval hit-rate/MRR (see
     app/evaluation/metrics.py), computed from this app's own grader
     output and eval_dataset.json's optional `relevant_sources` field --
     metrics specific to *this* app's citation/retrieval behavior, not
     proxied through a separately-scored external framework.
  3. Model-disagreement tracking: run the same question set once per
     configured provider and report how much their groundedness scores
     diverge on the same question -- useful on its own, and a structural
     precondition for gating a provider/model change (gap #5 asked for
     "regression gates for every provider/model change"; you need a way
     to compare providers before you can gate a change from one to
     another).

Usage:

    python -m app.evaluation.eval_runner
    python -m app.evaluation.eval_runner --providers openai,anthropic
    python -m app.evaluation.eval_runner --gate      # exit 1 on regression

`--gate` compares this run's aggregate against the most recent previous run
(app/evaluation/results/latest.json) and fails (non-zero exit, suitable for
a CI step) if mean groundedness drops by more than
settings.eval_regression_tolerance, or falls below
settings.eval_min_groundedness_score outright.

This calls real LLM providers and needs their API keys configured, so
unlike the hermetic pytest suite it is meant to be run explicitly (a
scheduled or manually-triggered CI job, or by hand after a prompt/
provider/chunking change) -- see .github/workflows/ci.yml's eval-regression
job, which only runs on workflow_dispatch/schedule, never on every push.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

from app.config import settings
from app.evaluation.metrics import (
    citation_precision_recall,
    evidence_coverage,
    provider_disagreement,
    retrieval_hit_rate,
    retrieval_mrr,
)
from app.graph.pipeline import run_pipeline

EVAL_SET_PATH = Path(__file__).parent / "eval_dataset.json"
RESULTS_DIR = Path(__file__).parent / "results"
LATEST_PATH = RESULTS_DIR / "latest.json"


def _load_eval_set() -> list[dict]:
    with open(EVAL_SET_PATH) as f:
        return json.load(f)


def _run_case(case: dict) -> dict:
    final_state = run_pipeline(case["question"])
    cited_sources = [d.get("source") for d in final_state.get("cited_docs", []) if d.get("source")]
    retrieved_sources = [d.get("source") for d in final_state.get("docs", []) if d.get("source")]
    relevant_sources = case.get("relevant_sources") or []
    citation_metrics = citation_precision_recall(final_state.get("claims", []))

    result = {
        "question": case["question"],
        "answer": final_state.get("answer", ""),
        "groundedness_score": final_state.get("groundedness_score", 0.0),
        "grounded": bool(final_state.get("grounded", False)),
        "relevant": bool(final_state.get("relevant", False)),
        "citation_precision": citation_metrics["precision"],
        "citation_recall": citation_metrics["recall"],
        "num_claims": citation_metrics["num_claims"],
        "cited_sources": cited_sources,
        # Evidence-plane coverage (see app/evidence/registry.py and
        # metrics.py's evidence_coverage) -- separate from citation
        # precision/recall above: this checks whether citations resolve to
        # a *durable* evidence_id, not whether they're judged supported.
        "evidence_coverage": evidence_coverage(final_state.get("claims", [])),
        "confidence": (final_state.get("confidence") or {}).get("overall"),
        "arbitration_ran": bool((final_state.get("arbitration") or {}).get("ran")),
        "contradictions_flagged": len((final_state.get("arbitration") or {}).get("contradictions") or []),
    }
    if relevant_sources:
        result["retrieval_hit_rate"] = retrieval_hit_rate(retrieved_sources, relevant_sources)
        result["retrieval_mrr"] = retrieval_mrr(retrieved_sources, relevant_sources)
    return result


def _aggregate(case_results: list[dict]) -> dict:
    def avg(key: str) -> float | None:
        values = [r[key] for r in case_results if key in r]
        return round(statistics.fmean(values), 4) if values else None

    return {
        "num_cases": len(case_results),
        "mean_groundedness_score": avg("groundedness_score"),
        "grounded_rate": (
            round(sum(1 for r in case_results if r["grounded"]) / len(case_results), 4) if case_results else None
        ),
        "mean_citation_precision": avg("citation_precision"),
        "mean_citation_recall": avg("citation_recall"),
        "mean_retrieval_hit_rate": avg("retrieval_hit_rate"),
        "mean_retrieval_mrr": avg("retrieval_mrr"),
        "mean_evidence_coverage": avg("evidence_coverage"),
        "mean_confidence": avg("confidence"),
        "total_contradictions_flagged": sum(r.get("contradictions_flagged", 0) for r in case_results),
    }


def run_for_provider(provider: str) -> dict:
    case_results = [_run_case(case) for case in _load_eval_set()]
    return {"provider": provider, "cases": case_results, "aggregate": _aggregate(case_results)}


def run(providers: list[str]) -> dict:
    # Providers are selected by temporarily overriding the process-wide
    # settings singleton that app/agents/llm.py reads from -- there is no
    # per-call provider override plumbed through run_pipeline today. Safe
    # here because this script is a single-process, single-threaded batch
    # job, not a request handler running concurrently with other requests
    # that also read settings.llm_provider.
    original_provider = settings.llm_provider
    runs = []
    try:
        for provider in providers:
            settings.llm_provider = provider
            runs.append(run_for_provider(provider))
    finally:
        settings.llm_provider = original_provider

    disagreement = None
    if len(runs) > 1:
        per_question: dict[str, dict[str, float]] = {}
        for run_result in runs:
            for case in run_result["cases"]:
                per_question.setdefault(case["question"], {})[run_result["provider"]] = case["groundedness_score"]
        disagreement = {question: provider_disagreement(scores) for question, scores in per_question.items()}

    return {"timestamp": datetime.now(timezone.utc).isoformat(), "runs": runs, "disagreement": disagreement}


def _persist(report: dict) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = RESULTS_DIR / f"{stamp}.json"
    with open(path, "w") as f:
        json.dump(report, f, indent=2)
    with open(LATEST_PATH, "w") as f:
        json.dump(report, f, indent=2)
    return path


def _previous_run() -> dict | None:
    if not LATEST_PATH.exists():
        return None
    with open(LATEST_PATH) as f:
        return json.load(f)


def _check_regression(report: dict, previous: dict | None) -> list[str]:
    problems: list[str] = []
    for run_result in report["runs"]:
        provider = run_result["provider"]
        score = run_result["aggregate"].get("mean_groundedness_score")
        if score is not None and score < settings.eval_min_groundedness_score:
            problems.append(
                f"[{provider}] mean groundedness {score:.3f} is below the floor "
                f"{settings.eval_min_groundedness_score:.3f}"
            )
        coverage = run_result["aggregate"].get("mean_evidence_coverage")
        if coverage is not None and coverage < settings.eval_min_evidence_coverage:
            problems.append(
                f"[{provider}] mean evidence_coverage {coverage:.3f} is below the floor "
                f"{settings.eval_min_evidence_coverage:.3f} -- citations aren't resolving to durable evidence_ids"
            )
        if previous is None:
            continue
        previous_run = next((r for r in previous.get("runs", []) if r.get("provider") == provider), None)
        if previous_run is None:
            continue
        previous_score = previous_run["aggregate"].get("mean_groundedness_score")
        if score is not None and previous_score is not None and score < previous_score - settings.eval_regression_tolerance:
            problems.append(
                f"[{provider}] mean groundedness regressed from {previous_score:.3f} to {score:.3f} "
                f"(tolerance {settings.eval_regression_tolerance:.3f})"
            )
        previous_coverage = previous_run["aggregate"].get("mean_evidence_coverage")
        if (
            coverage is not None
            and previous_coverage is not None
            and coverage < previous_coverage - settings.eval_regression_tolerance
        ):
            problems.append(
                f"[{provider}] mean evidence_coverage regressed from {previous_coverage:.3f} to {coverage:.3f} "
                f"(tolerance {settings.eval_regression_tolerance:.3f})"
            )
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--providers",
        default=settings.llm_provider,
        help="Comma-separated providers to run and compare, e.g. 'openai,anthropic'. "
        "Defaults to the single configured LLM_PROVIDER.",
    )
    parser.add_argument("--gate", action="store_true", help="Exit 1 on a regression or a below-floor score.")
    args = parser.parse_args()

    providers = [p.strip() for p in args.providers.split(",") if p.strip()]
    previous = _previous_run()
    report = run(providers)
    path = _persist(report)

    for run_result in report["runs"]:
        print(f"== {run_result['provider']} ==")
        print(json.dumps(run_result["aggregate"], indent=2))
    if report["disagreement"]:
        print("== provider disagreement (groundedness spread per question) ==")
        print(json.dumps(report["disagreement"], indent=2))
    print(f"saved: {path}")

    if args.gate:
        problems = _check_regression(report, previous)
        if problems:
            print("REGRESSION GATE FAILED:")
            for problem in problems:
                print(f"  - {problem}")
            sys.exit(1)
        print("regression gate passed")


if __name__ == "__main__":
    main()
