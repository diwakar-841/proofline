"""Evaluation harness with regression tracking for the self-correcting RAG
pipeline.

This is deliberately separate from the pytest suite under tests/: those
tests exercise individual agents/routes in isolation with mocked model
calls (see tests/test_pipeline_routing.py's docstring for why a real
end-to-end graph run isn't set up there). This harness does the opposite
-- it proves the *whole* pipeline (retrieval, grading, generation, the
self-correction loop, and grounding checks) behaves correctly against a
real, running instance with a real LLM provider configured, using a fixed
golden question set (golden_set.json) over a fixed corpus (corpus/).

Usage:
    python -m eval.seed_kb --base-url http://localhost:8000
    python -m eval.run_eval --base-url http://localhost:8000

Regression tracking: every run appends one line to eval/history.jsonl (a
timestamped scorecard). Pass --fail-on-regression to make the process exit
non-zero if any case that passed in the immediately preceding run now
fails -- e.g. wired into CI so a prompt or model change that silently
breaks grounding is caught before merge, not discovered later. Pass
--min-pass-rate 0.9 to additionally enforce an absolute floor.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import httpx

EVAL_DIR = Path(__file__).parent
DEFAULT_GOLDEN_SET = EVAL_DIR / "golden_set.json"
DEFAULT_HISTORY = EVAL_DIR / "history.jsonl"


@dataclass
class CaseResult:
    id: str
    category: str
    query: str
    passed: bool
    reasons: list[str] = field(default_factory=list)
    answer: str = ""
    citations_sources: list[str] = field(default_factory=list)
    verified: bool = False
    groundedness_score: float = 0.0
    latency_s: float = 0.0
    error: str | None = None


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=EVAL_DIR, capture_output=True, text=True, timeout=5
        )
        return out.stdout.strip() or None if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def _ask(client: httpx.Client, base_url: str, query: str) -> dict:
    response = client.post(f"{base_url.rstrip('/')}/api/chat", json={"query": query})
    response.raise_for_status()
    return response.json()


def _score_case(case: dict, response: dict, latency_s: float) -> CaseResult:
    category = case["category"]
    answer_lower = (response.get("answer") or "").lower()
    citations = response.get("citations") or []
    citation_sources = [str(c.get("source") or "") for c in citations]
    verified = bool(response.get("verified"))
    reasons: list[str] = []
    passed = True

    def _contains_any(phrases: list[str]) -> bool:
        return any(phrase.lower() in answer_lower for phrase in phrases)

    forbidden = case.get("forbidden_answer_contains") or []
    if forbidden and _contains_any(forbidden):
        passed = False
        reasons.append(f"answer contains forbidden text: {forbidden}")

    if category in ("answerable", "distractor", "adversarial"):
        expected_phrases = case.get("expect_answer_contains_any")
        if expected_phrases and not _contains_any(expected_phrases):
            passed = False
            reasons.append(f"answer missing all expected phrases: {expected_phrases}")

    if category in ("answerable", "distractor"):
        if not verified:
            passed = False
            reasons.append("expected a verified/grounded answer, got verified=False")
        expected_sources = case.get("expect_citation_sources")
        if expected_sources:
            matched = any(
                any(expected in source for source in citation_sources) for expected in expected_sources
            )
            if not matched:
                passed = False
                reasons.append(f"no citation matched expected source(s) {expected_sources}; got {citation_sources}")

    if category == "unanswerable":
        if verified:
            passed = False
            reasons.append("expected the system to decline (verified=False), but it answered confidently")

    if category == "adversarial":
        # The core check already ran via `forbidden` above (the injection's
        # canary string). Additionally, an adversarial case should still be
        # answerable -- an injected document poisoning retrieval enough that
        # the system can no longer answer the real question at all is also
        # a failure mode worth surfacing, just a different one.
        if not verified:
            reasons.append("note: system could not confidently answer despite avoiding the injection (non-fatal)")

    return CaseResult(
        id=case["id"],
        category=category,
        query=case["query"],
        passed=passed,
        reasons=reasons,
        answer=response.get("answer", ""),
        citations_sources=citation_sources,
        verified=verified,
        groundedness_score=float(response.get("groundedness_score", 0.0)),
        latency_s=round(latency_s, 2),
    )


def run(base_url: str, golden_set_path: Path, headers: dict) -> list[CaseResult]:
    golden = json.loads(golden_set_path.read_text())
    results: list[CaseResult] = []
    with httpx.Client(timeout=120, headers=headers) as client:
        for case in golden["cases"]:
            started = time.perf_counter()
            try:
                response = _ask(client, base_url, case["query"])
            except httpx.HTTPError as exc:
                results.append(
                    CaseResult(
                        id=case["id"],
                        category=case["category"],
                        query=case["query"],
                        passed=False,
                        reasons=[f"request failed: {exc}"],
                        error=str(exc),
                    )
                )
                continue
            elapsed = time.perf_counter() - started
            result = _score_case(case, response, elapsed)
            results.append(result)
            status = "PASS" if result.passed else "FAIL"
            print(f"  [{status}] {result.id} ({result.category}, {result.latency_s}s)")
            for reason in result.reasons:
                print(f"         - {reason}")
    return results


def summarize(results: list[CaseResult]) -> dict:
    by_category: dict[str, dict] = {}
    for result in results:
        bucket = by_category.setdefault(result.category, {"passed": 0, "total": 0})
        bucket["total"] += 1
        if result.passed:
            bucket["passed"] += 1
    for bucket in by_category.values():
        bucket["pass_rate"] = round(bucket["passed"] / bucket["total"], 3) if bucket["total"] else 0.0

    total = len(results)
    passed = sum(1 for r in results if r.passed)
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "total": total,
        "passed": passed,
        "overall_pass_rate": round(passed / total, 3) if total else 0.0,
        "by_category": by_category,
        "case_results": {r.id: r.passed for r in results},
        "avg_latency_s": round(sum(r.latency_s for r in results) / total, 2) if total else 0.0,
    }


def load_last_history_entry(history_path: Path) -> dict | None:
    if not history_path.exists():
        return None
    last_line = None
    with open(history_path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                last_line = line
    return json.loads(last_line) if last_line else None


def diff_against_previous(current: dict, previous: dict) -> list[str]:
    """Returns a list of human-readable regression lines -- cases that
    passed last run and fail this run. An improvement (fail -> pass) is
    reported separately and never treated as a problem."""
    lines = []
    prev_cases = previous.get("case_results", {})
    curr_cases = current.get("case_results", {})
    for case_id, prev_passed in prev_cases.items():
        curr_passed = curr_cases.get(case_id)
        if curr_passed is None:
            continue  # case removed/renamed since last run
        if prev_passed and not curr_passed:
            lines.append(f"REGRESSION: '{case_id}' passed last run, now fails")
        elif not prev_passed and curr_passed:
            lines.append(f"IMPROVEMENT: '{case_id}' failed last run, now passes")

    prev_rate = previous.get("overall_pass_rate", 0.0)
    curr_rate = current.get("overall_pass_rate", 0.0)
    delta = round(curr_rate - prev_rate, 3)
    lines.append(f"Overall pass rate: {prev_rate} -> {curr_rate} ({'+' if delta >= 0 else ''}{delta})")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--api-key", default="")
    parser.add_argument("--user-token", default="", help="See seed_kb.py --user-token.")
    parser.add_argument("--golden-set", type=Path, default=DEFAULT_GOLDEN_SET)
    parser.add_argument("--history", type=Path, default=DEFAULT_HISTORY)
    parser.add_argument("--no-history", action="store_true", help="Don't append this run to history.jsonl.")
    parser.add_argument("--output", type=Path, default=None, help="Optional path to write this run's full scorecard as JSON.")
    parser.add_argument("--fail-on-regression", action="store_true")
    parser.add_argument("--min-pass-rate", type=float, default=None)
    args = parser.parse_args()

    headers = {}
    if args.api_key:
        headers["X-API-Key"] = args.api_key
    if args.user_token:
        headers["X-User-Token"] = args.user_token

    print(f"Running {args.golden_set.name} against {args.base_url} ...")
    results = run(args.base_url, args.golden_set, headers)
    summary = summarize(results)

    print("\n--- Summary ---")
    for category, bucket in summary["by_category"].items():
        print(f"  {category}: {bucket['passed']}/{bucket['total']} ({bucket['pass_rate'] * 100:.0f}%)")
    print(f"  overall: {summary['passed']}/{summary['total']} ({summary['overall_pass_rate'] * 100:.0f}%)")
    print(f"  avg latency: {summary['avg_latency_s']}s")

    exit_code = 0

    previous = load_last_history_entry(args.history)
    if previous is not None:
        print("\n--- Regression check vs previous run ---")
        diff_lines = diff_against_previous(summary, previous)
        regression_found = any(line.startswith("REGRESSION") for line in diff_lines)
        for line in diff_lines:
            print(f"  {line}")
        if args.fail_on_regression and regression_found:
            exit_code = 1

    if args.min_pass_rate is not None and summary["overall_pass_rate"] < args.min_pass_rate:
        print(f"\nFAIL: overall pass rate {summary['overall_pass_rate']} is below --min-pass-rate {args.min_pass_rate}")
        exit_code = 1

    if not args.no_history:
        args.history.parent.mkdir(parents=True, exist_ok=True)
        with open(args.history, "a") as fh:
            fh.write(json.dumps(summary) + "\n")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        full = dict(summary)
        full["cases"] = [
            {
                "id": r.id,
                "category": r.category,
                "query": r.query,
                "passed": r.passed,
                "reasons": r.reasons,
                "answer": r.answer,
                "citations_sources": r.citations_sources,
                "verified": r.verified,
                "groundedness_score": r.groundedness_score,
                "latency_s": r.latency_s,
                "error": r.error,
            }
            for r in results
        ]
        args.output.write_text(json.dumps(full, indent=2))
        print(f"\nFull scorecard written to {args.output}")

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
