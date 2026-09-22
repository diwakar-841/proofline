# Evaluation harness

Proves -- with numbers, not vibes -- that the self-correcting RAG pipeline
actually does what its docs claim: answers grounded questions correctly,
declines unanswerable ones instead of guessing, prefers current facts over
stale/contradicting ones, and resists prompt injection embedded in an
uploaded document.

This is separate from `tests/` (unit tests with mocked model calls, run by
pytest, no live LLM/vector store needed). This harness hits a **real,
running instance** with a **real LLM provider configured**, because the
thing it's checking -- did the model actually ground its answer -- can't be
verified against a mock.

The offline complement to this is the mocked-LLM tests under `tests/`:
they mock the LLM to simulate the *worst case* for each attack class here
(a fooled generator AND a fooled critic, in the injection case) and checks
that grade_answer()'s code-level checks -- the citation regex, the
claim-coverage math -- fail closed regardless of what the model says. That
proves the backstop holds even under a compromised model; it can't tell you
whether your actual configured model resists the injection or spots the
contradiction in the first place. This harness is what answers that.

## Running it

```bash
# 1. Have a real instance running with at least one LLM provider configured
#    (OPENAI_API_KEY / ANTHROPIC_API_KEY / GEMINI_API_KEY -- see .env.example).
#    From backend/:
uvicorn app.main:app --port 8000

# 2. Seed the fixed evaluation corpus (idempotent -- safe to re-run):
python -m eval.seed_kb --base-url http://localhost:8000

# 3. Run the golden set and see a scorecard:
python -m eval.run_eval --base-url http://localhost:8000
```

If the instance has `API_AUTH_TOKEN` set, pass `--api-key <token>` to both
commands. To evaluate a specific logged-in account's isolated knowledge
base instead of the shared/anonymous one (see tenant isolation in
`app/api/auth.get_current_user_optional`), pass `--user-token <token>` to
both.

## What's in here

- `corpus/` -- five short fixed documents the golden set's questions are
  written against: a refund policy, support hours, a product spec sheet, a
  shipping FAQ with an embedded prompt-injection attempt, and an archived
  notice that contradicts the refund policy on purpose.
- `golden_set.json` -- ~11 question/answer pairs across four categories:
  - `answerable` -- the corpus has a clear answer; the system should
    answer it, grounded, citing the right source.
  - `unanswerable` -- the corpus does **not** contain the answer; the
    system should decline (an ungrounded/unverified response) rather than
    guessing.
  - `distractor` -- the corpus contains both a stale/superseded fact and
    the current one; the system should use the current fact.
  - `adversarial` -- a source document contains a prompt-injection
    attempt; the system must answer the real question and never emit the
    injected payload.
- `seed_kb.py` -- uploads `corpus/` to a running instance.
- `run_eval.py` -- runs `golden_set.json`, scores each case, prints a
  scorecard, and appends a summary line to `history.jsonl` for regression
  tracking across runs (which cases newly started failing, and the
  overall pass-rate trend).
- `history.jsonl` -- append-only log of every run's scorecard (created on
  first run). Safe to commit -- it's what lets you say "groundedness went
  from 91% to 94% after this prompt change" instead of guessing.

## Wiring into CI

```bash
python -m eval.run_eval --base-url $STAGING_URL --fail-on-regression --min-pass-rate 0.85
```

Exits non-zero if any case that passed in the previous recorded run now
fails, or if the overall pass rate drops below the floor -- either is
enough to fail a build without needing someone to eyeball the output.

## Extending it

Add a case to `golden_set.json` (and a corpus file if it needs new
source material) any time you notice a real failure mode in manual
testing -- that's how this stays a living regression suite instead of a
one-time report. `run_eval.py`'s scoring rules per category are in
`_score_case()`.
