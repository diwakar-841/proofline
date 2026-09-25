"""Unit tests for app/agents/arbiter.py, mocking the LLM call the same way
test_agents.py does for GraderAgent -- so arbitration logic is tested
without hitting a real provider."""
from unittest.mock import patch

from app.agents import arbiter
from app.config import settings


def _with_providers(critic: str, validator: str):
    """Context manager-free helper: caller must restore via the returned
    tuple of originals (see eval_runner.py's run() for the same
    temporarily-override-the-settings-singleton pattern)."""
    original = (settings.critic_provider, settings.validator_provider)
    settings.critic_provider = critic
    settings.validator_provider = validator
    return original


def _restore(original: tuple[str, str]) -> None:
    settings.critic_provider, settings.validator_provider = original


def test_other_provider_is_none_when_only_one_role_is_configured():
    original = _with_providers("", "")
    try:
        assert arbiter._other_provider("critic") is None
    finally:
        _restore(original)


def test_other_provider_is_none_when_both_roles_name_the_same_provider():
    original = _with_providers("openai", "openai")
    try:
        assert arbiter._other_provider("critic") is None
    finally:
        _restore(original)


def test_other_provider_resolves_when_roles_differ():
    original = _with_providers("openai", "anthropic")
    try:
        assert arbiter._other_provider("critic") == "anthropic"
        assert arbiter._other_provider("validator") == "openai"
    finally:
        _restore(original)


def test_verify_independently_is_a_documented_no_op_without_a_second_provider():
    original = _with_providers("", "")
    try:
        result, model_calls = arbiter.verify_independently("q", [{"text": "ctx"}], "answer", 0.9, "critic")
        assert result["ran"] is False
        assert model_calls == []
    finally:
        _restore(original)


def test_verify_independently_reports_score_spread_when_a_second_provider_runs():
    original = _with_providers("openai", "anthropic")
    try:
        with patch("app.agents.arbiter.call_json", return_value={"grounded": True, "score": 0.5, "reason": "ok"}), \
             patch("app.agents.arbiter.last_model_call", return_value={"provider": "anthropic", "model": "test"}):
            result, model_calls = arbiter.verify_independently("q", [{"text": "ctx"}], "answer", 0.9, "critic")
        assert result["ran"] is True
        assert result["secondary_role"] == "validator"
        assert result["score_spread"] == 0.4
        assert len(model_calls) == 1
    finally:
        _restore(original)


def test_verify_independently_fails_open_on_error():
    original = _with_providers("openai", "anthropic")
    try:
        with patch("app.agents.arbiter.call_json", side_effect=RuntimeError("api down")):
            result, model_calls = arbiter.verify_independently("q", [{"text": "ctx"}], "answer", 0.9, "critic")
        assert result["ran"] is False
        assert model_calls == []
    finally:
        _restore(original)


def test_find_contradictions_flags_opposite_verdicts_on_shared_evidence():
    claims = [
        {"claim": "The refund window is 30 days.", "supported": True, "citation_indices": [1]},
        {"claim": "There is no refund window.", "supported": False, "citation_indices": [1]},
        {"claim": "Unrelated claim.", "supported": True, "citation_indices": [2]},
    ]
    contradictions = arbiter.find_contradictions(claims)
    assert len(contradictions) == 1
    assert contradictions[0]["shared_citation_indices"] == [1]


def test_find_contradictions_ignores_claims_with_no_shared_citations():
    claims = [
        {"claim": "a", "supported": True, "citation_indices": [1]},
        {"claim": "b", "supported": False, "citation_indices": [2]},
    ]
    assert arbiter.find_contradictions(claims) == []


def test_arbitrate_is_a_no_op_when_disabled_via_settings():
    original_enabled = settings.enable_arbitration
    settings.enable_arbitration = False
    try:
        result, model_calls = arbiter.arbitrate("q", [{"text": "ctx"}], "answer", {"score": 0.9, "claims": []}, "critic")
        assert result["ran"] is False
        assert model_calls == []
    finally:
        settings.enable_arbitration = original_enabled
