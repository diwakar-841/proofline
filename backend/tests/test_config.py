import pytest

from app.config import Settings


def _settings(**overrides) -> Settings:
    # _env_file=None makes this hermetic: without it, pydantic-settings would
    # load whatever backend/.env happens to contain on the machine running
    # the tests, making these tests depend on developer-local state instead
    # of the kwargs actually under test.
    return Settings(_env_file=None, **overrides)  # type: ignore[call-arg]


def _base_production_kwargs(**overrides):
    kwargs = dict(
        environment="production",
        api_auth_token="a-real-token",
        database_url="postgresql+pg8000://app:realpassword@prod-db.internal:5432/proofline",
        allowed_origins="https://app.example.com",
        auth_jwt_secret="a-long-random-secret-for-tests-only-0123456789",
        smtp_host="smtp.example.com",
        require_user_auth=True,
    )
    kwargs.update(overrides)
    return kwargs


def test_production_with_safe_config_is_allowed():
    settings = _settings(**_base_production_kwargs())
    assert settings.environment == "production"


def test_production_rejects_missing_auth_token():
    with pytest.raises(ValueError, match="API_AUTH_TOKEN"):
        _settings(**_base_production_kwargs(api_auth_token=""))


def test_production_rejects_shared_anonymous_workspace():
    with pytest.raises(ValueError, match="REQUIRE_USER_AUTH"):
        _settings(**_base_production_kwargs(require_user_auth=False))


def test_production_rejects_default_database_url():
    with pytest.raises(ValueError, match="DATABASE_URL"):
        _settings(**_base_production_kwargs(
            database_url="postgresql+pg8000://postgres:postgres@127.0.0.1:5432/proofline",
        ))


def test_production_rejects_default_cors_origin():
    with pytest.raises(ValueError, match="ALLOWED_ORIGINS"):
        _settings(**_base_production_kwargs(allowed_origins="http://localhost:5173"))


def test_development_environment_is_unaffected_by_insecure_defaults():
    """The checks are production-only -- local/dev installs (including a
    single-user Termux install with no auth token) must keep working."""
    settings = _settings(environment="development")
    assert settings.auth_enabled is False


def test_production_rejects_missing_jwt_secret():
    with pytest.raises(ValueError, match="AUTH_JWT_SECRET"):
        _settings(**_base_production_kwargs(auth_jwt_secret=""))


def test_production_rejects_missing_smtp_host():
    """Without SMTP the verification code / reset link is only written to the
    log, so anyone able to read logs could take over an account."""
    with pytest.raises(ValueError, match="SMTP_HOST"):
        _settings(**_base_production_kwargs(smtp_host=""))


def test_production_rejects_wildcard_cors_origin():
    with pytest.raises(ValueError, match="ALLOWED_ORIGINS"):
        _settings(**_base_production_kwargs(allowed_origins="*"))


@pytest.mark.parametrize(
    "field", ["llm_max_attempts", "llm_circuit_breaker_failures", "llm_circuit_breaker_seconds", "max_pdf_pages"]
)
def test_positive_integer_settings_reject_zero(field):
    with pytest.raises(ValueError):
        _settings(**{field: 0})


@pytest.mark.parametrize("field", ["llm_timeout_seconds", "qdrant_timeout_seconds", "sql_timeout_seconds"])
def test_timeout_settings_reject_zero(field):
    with pytest.raises(ValueError):
        _settings(**{field: 0})
