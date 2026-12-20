from pathlib import Path

import pytest

from scripts.pilot_preflight import run_preflight


@pytest.fixture
def env(tmp_path):
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<!doctype html><div id=\"root\"></div>", encoding="utf-8")
    (dist / "assets" / "app.js").write_text("// synthetic asset\n", encoding="utf-8")
    api_env = tmp_path / "api.env"
    api_env.write_text("", encoding="utf-8")
    postgres_password = tmp_path / "postgres-password"
    postgres_password.write_text("synthetic-only\n", encoding="utf-8")
    return {
        "DATABASE_URL": "postgresql://pilot:synthetic-password@postgres:5432/travel",
        "ADMIN_TOKEN": "a" * 40,
        "AUTH_BEARER_TOKENS": "invited_traveler:" + "b" * 24,
        "AUTH_DEFAULT_PRINCIPAL_ID": "invited_traveler",
        "AUTH_DISABLE": "0",
        "AUTH_DISABLE_ADMIN": "0",
        "PILOT_SERPAPI_MONTHLY_ATTEMPT_LIMIT": "100",
        "PILOT_TRAVELER_MONTHLY_ATTEMPT_LIMIT": "5",
        "SERPAPI_KEY_1": "synthetic-serpapi-key",
        "LLM_MODE": "ollama_only",
        "ENFORCE_SECRET_ENV_VALIDATION": "1",
        "API_IMAGE": "registry.example.test/travel@sha256:" + "c" * 64,
        "FRONTEND_DIST_DIR": str(Path(dist).resolve()),
        "PILOT_ANALYTICS_COOKIE_SECURE": "1",
        "TRAVEL_DOMAIN": "https://staging.example.test",
        "TLS_ACME_EMAIL": "ops@example.test",
        "API_ENV_FILE": str(api_env),
        "POSTGRES_PASSWORD_FILE": str(postgres_password),
    }


def test_valid_synthetic_config_passes_without_external_calls(env):
    result = run_preflight(env)
    assert result["ok"] is True
    assert result["errors"] == []
    assert result["external_evidence"]


def test_render_aliases_pass_provider_preflight(env):
    env.pop("SERPAPI_KEY_1")
    env["SERPAPI_API_KEY"] = "synthetic-serpapi-alias"
    env["OPENAI_API_KEY"] = "synthetic-openai-alias"
    env["LLM_MODE"] = "cloud_only"

    result = run_preflight(env)

    assert result["ok"] is True
    assert result["errors"] == []


def test_missing_and_unsafe_config_fails_without_leaking_values(env):
    env.update(
        DATABASE_URL="sqlite:///secret.db",
        ADMIN_TOKEN="short-secret-token",
        AUTH_DISABLE="1",
        PILOT_SERPAPI_MONTHLY_ATTEMPT_LIMIT="0",
        PILOT_TRAVELER_MONTHLY_ATTEMPT_LIMIT="not-a-number",
        AUTH_BEARER_TOKENS="invited_traveler:secret-token-value",
    )
    result = run_preflight(env)
    assert result["ok"] is False
    rendered = " ".join(result["errors"])
    assert "secret.db" not in rendered
    assert "secret-token-value" not in rendered
    assert "short-secret-token" not in rendered


def test_per_traveler_limit_cannot_exceed_pilot_limit(env):
    env["PILOT_TRAVELER_MONTHLY_ATTEMPT_LIMIT"] = "101"
    result = run_preflight(env)
    assert result["ok"] is False
    assert any("cannot exceed" in message for message in result["errors"])


def test_missing_or_mutable_release_inputs_fail_closed(env):
    env.update(
        ENFORCE_SECRET_ENV_VALIDATION="0",
        API_IMAGE="registry.example.test/travel:latest",
        FRONTEND_DIST_DIR="/path/that/is/not/a/build",
    )
    result = run_preflight(env)
    assert result["ok"] is False
    assert any("ENFORCE_SECRET_ENV_VALIDATION" in message for message in result["errors"])
    assert any("API_IMAGE" in message for message in result["errors"])
    assert any("FRONTEND_DIST_DIR" in message for message in result["errors"])


def test_frontend_dist_dir_must_be_absolute(env):
    env["FRONTEND_DIST_DIR"] = "frontend-levasion/dist"
    result = run_preflight(env)
    assert result["ok"] is False
    assert any("absolute" in message for message in result["errors"])


def test_secret_files_must_exist_and_llm_mode_must_be_valid(env):
    env.update(
        API_ENV_FILE="/run/secrets/missing-api.env",
        POSTGRES_PASSWORD_FILE="/run/secrets/missing-postgres-password",
        LLM_MODE="bogus_mode",
    )
    result = run_preflight(env)
    assert result["ok"] is False
    rendered = " ".join(result["errors"])
    assert "API_ENV_FILE must point to an existing file" in rendered
    assert "POSTGRES_PASSWORD_FILE must point to an existing file" in rendered
    assert "LLM_MODE" in rendered


def test_staging_rejects_test_bypass_and_insecure_or_missing_operator_inputs(env):
    env.update(
        TESTING="1",
        PILOT_ANALYTICS_COOKIE_SECURE="0",
        TRAVEL_DOMAIN="http://staging.example.test",
        TLS_ACME_EMAIL="",
        API_ENV_FILE="",
        POSTGRES_PASSWORD_FILE="",
    )
    result = run_preflight(env)
    assert result["ok"] is False
    rendered = " ".join(result["errors"])
    for expected in ("TESTING", "PILOT_ANALYTICS_COOKIE_SECURE", "TRAVEL_DOMAIN", "TLS_ACME_EMAIL", "API_ENV_FILE", "POSTGRES_PASSWORD_FILE"):
        assert expected in rendered


def test_malformed_urls_fail_without_exposing_values(env):
    env["DATABASE_URL"] = "postgresql://pilot:secret@[invalid/travel"
    env["TRAVEL_DOMAIN"] = "https://operator:secret@staging.example.test/path?token=secret"
    result = run_preflight(env)
    assert result["ok"] is False
    rendered = " ".join(result["errors"])
    assert "DATABASE_URL" in rendered
    assert "TRAVEL_DOMAIN" in rendered
    assert "secret" not in rendered
