import hashlib
import json
import os
import stat
from pathlib import Path

from scripts.pilot_offline_readiness import check, main, tree_sha256


def _fixture(tmp_path: Path):
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<!doctype html>", encoding="utf-8")
    (dist / "assets" / "app.js").write_text("same-origin", encoding="utf-8")
    api = tmp_path / "api.env"
    postgres_password = tmp_path / "postgres-password"
    postgres_password.write_text("synthetic-only\n", encoding="utf-8")
    api.write_text(
        "\n".join([
            "DATABASE_URL=postgresql://pilot:synthetic-password@postgres:5432/travel",
            "ADMIN_TOKEN=" + "a" * 40,
            "AUTH_BEARER_TOKENS=invited_traveler:" + "b" * 24,
            "AUTH_DISABLE=0",
            "AUTH_DISABLE_ADMIN=0",
            "TESTING=0",
            "ENFORCE_SECRET_ENV_VALIDATION=1",
            "PILOT_ANALYTICS_COOKIE_SECURE=1",
            "SERPAPI_KEY_1=synthetic-serpapi-key",
            "LLM_MODE=ollama_only",
            "TLS_ACME_EMAIL=ops@example.test",
            "POSTGRES_PASSWORD_FILE=" + str(postgres_password),
            "BOOKING_HANDOFF_RESOLVE_ALLOW_LOCAL_DEV_WITHOUT_AUTH=false",
        ]) + "\n",
        encoding="utf-8",
    )
    os.chmod(api, stat.S_IRUSR | stat.S_IWUSR)
    env = {
        "API_IMAGE": "registry.example.test/travel@sha256:" + "a" * 64,
        "API_ENV_FILE": str(api),
        "FRONTEND_DIST_DIR": str(dist),
        "TRAVEL_DOMAIN": "https://staging.example.test",
        "PILOT_SERPAPI_MONTHLY_ATTEMPT_LIMIT": "10",
        "PILOT_TRAVELER_MONTHLY_ATTEMPT_LIMIT": "2",
        "PILOT_RELEASE_GATE": "1",
        "EXPECTED_RELEASE_COMMIT": "b" * 40,
    }
    compose = tmp_path / "compose.prod.yml"
    compose.write_text("""services:\n  api:\n    environment:\n      PILOT_RELEASE_GATE: \"1\"\n""", encoding="utf-8")
    manifest = tmp_path / "release.json"
    manifest.write_text(json.dumps({
        "source_commit": "b" * 40,
        "api_image": env["API_IMAGE"],
        "compose_overlay_sha256": hashlib.sha256(compose.read_bytes()).hexdigest(),
        "api_env_sha256": hashlib.sha256(api.read_bytes()).hexdigest(),
        "frontend_dist_sha256": tree_sha256(dist),
        "frontend_api_base_url": "same-origin",
        "reviewed_by": "synthetic-operator",
        "reviewed_at_utc": "2026-12-14T00:00:00Z",
    }), encoding="utf-8")
    return env, manifest, compose


def test_matching_release_inputs_pass_without_network(tmp_path):
    env, manifest, compose = _fixture(tmp_path / "first")
    result = check(env, manifest, compose)
    assert result["ok"] is True
    assert result["errors"] == []
    assert result["warnings"]


def test_digest_or_frontend_provenance_mismatch_fails_closed(tmp_path):
    env, manifest, compose = _fixture(tmp_path / "second")
    data = json.loads(manifest.read_text())
    data["api_image"] = env["API_IMAGE"].replace("a" * 64, "c" * 64)
    manifest.write_text(json.dumps(data))
    result = check(env, manifest, compose)
    assert result["ok"] is False
    assert any("api_image" in error for error in result["errors"])


def test_caps_and_gate_are_required(tmp_path):
    env, manifest, compose = _fixture(tmp_path)
    env.update(PILOT_SERPAPI_MONTHLY_ATTEMPT_LIMIT="0", PILOT_RELEASE_GATE="0")
    result = check(env, manifest, compose)
    assert result["ok"] is False
    assert any("readiness cap" in error for error in result["errors"])
    assert any("PILOT_RELEASE_GATE" in error for error in result["errors"])


def test_private_api_env_is_required(tmp_path):
    env, manifest, compose = _fixture(tmp_path)
    os.chmod(env["API_ENV_FILE"], 0o644)
    result = check(env, manifest, compose)
    assert result["ok"] is False
    assert any("mode 600" in error for error in result["errors"])


def test_compose_literal_and_local_handoff_bypass_are_required(tmp_path):
    env, manifest, compose = _fixture(tmp_path / "first")
    compose.write_text("services:\n  api:\n    environment:\n      PILOT_RELEASE_GATE: \"0\"\n", encoding="utf-8")
    manifest_data = json.loads(manifest.read_text())
    manifest_data["compose_overlay_sha256"] = hashlib.sha256(compose.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(manifest_data), encoding="utf-8")
    result = check(env, manifest, compose)
    assert any("trusted Compose overlay" in error for error in result["errors"])

    env, manifest, compose = _fixture(tmp_path / "second")
    api_path = Path(env["API_ENV_FILE"])
    api_path.write_text(api_path.read_text(encoding="utf-8").replace("false", "true"), encoding="utf-8")
    manifest_data = json.loads(manifest.read_text())
    manifest_data["api_env_sha256"] = hashlib.sha256(api_path.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(manifest_data), encoding="utf-8")
    result = check(env, manifest, compose)
    assert any("BOOKING_HANDOFF_RESOLVE_ALLOW_LOCAL_DEV_WITHOUT_AUTH" in error for error in result["errors"])


def test_conflicting_shell_override_is_rejected_without_value_disclosure(tmp_path, monkeypatch):
    env, manifest, compose = _fixture(tmp_path)
    compose_env = tmp_path / "compose.env"
    compose_env.write_text("PILOT_RELEASE_GATE=1\n", encoding="utf-8")
    monkeypatch.setenv("PILOT_RELEASE_GATE", "0")
    result = main(["--compose-env", str(compose_env), "--release-manifest", str(manifest), "--compose-file", str(compose)])
    assert result == 1


def test_operator_contracts_keep_provider_calls_and_backup_restore_bounded():
    smoke = Path("scripts/deploy_smoke.sh").read_text(encoding="utf-8")
    restore = Path("deploy/backup/compose_pg_restore_test.sh").read_text(encoding="utf-8")
    alerts = Path("monitoring/alerts.yml").read_text(encoding="utf-8")
    assert 'SMOKE_MODE="${SMOKE_MODE:-safe}"' in smoke
    assert 'POST /ask 422' in smoke
    assert 'SMOKE_ALLOW_PROVIDER' in smoke
    assert "backup-bound manifest checksum mismatch" in restore
    assert "DROP_EXISTING_SCRATCH_DB" in restore
    assert "HighHttp5xxRate" in alerts
