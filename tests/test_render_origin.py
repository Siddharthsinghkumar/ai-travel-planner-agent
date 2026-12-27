from pathlib import Path

from fastapi.testclient import TestClient

from api.app import app
from core import frontend_origin
from core.pilot_release_gate import validate_single_origin_pilot_auth


def _build_fixture_dist(tmp_path: Path) -> Path:
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<!doctype html><title>fixture</title>", encoding="utf-8")
    (dist / "assets" / "app.js").write_text("console.log('fixture')", encoding="utf-8")
    (dist / ".env").write_text("SECRET=fixture", encoding="utf-8")
    (dist / "assets" / "app.js.map").write_text("{}", encoding="utf-8")
    return dist


def test_explicit_render_mode_rejects_missing_build(monkeypatch, tmp_path):
    monkeypatch.setenv("SERVE_FRONTEND", "1")
    missing = tmp_path / "missing-dist"
    monkeypatch.setattr(frontend_origin, "FRONTEND_DIST", missing)
    try:
        frontend_origin.validate_frontend_dist()
    except RuntimeError as exc:
        assert "SERVE_FRONTEND=1" in str(exc)
    else:
        raise AssertionError("missing Render build must fail clearly")


def test_single_origin_pilot_requires_configured_invite_token():
    try:
        validate_single_origin_pilot_auth({})
    except RuntimeError as exc:
        assert "AUTH_BEARER_TOKENS" in str(exc)
    else:
        raise AssertionError("public pilot must not start without invite auth")


def test_render_origin_serves_spa_routes_and_hashed_assets_without_fallback(monkeypatch, tmp_path):
    monkeypatch.setenv("SERVE_FRONTEND", "1")
    monkeypatch.setattr(frontend_origin, "FRONTEND_DIST", _build_fixture_dist(tmp_path))

    with TestClient(app) as client:
        for route in ("/", "/planner", "/profile", "/checkout", "/account/verify", "/account/reset"):
            response = client.get(route)
            assert response.status_code == 200
            assert "fixture" in response.text

        asset = client.get("/assets/app.js")
        assert asset.status_code == 200
        assert asset.headers["content-type"].startswith("text/javascript")
        assert "immutable" in asset.headers["cache-control"]
        assert client.get("/assets/missing.js").status_code == 404
        assert client.get("/assets/app.js.map").status_code == 404
        assert client.get("/.env").status_code == 404
        assert client.get("/private.txt").status_code == 404
        assert client.get("/unknown-page").status_code == 404
        assert client.get("/ask").status_code == 405
        assert client.post("/unknown-api", json={}).status_code == 404


def test_render_origin_keeps_api_and_probes_reachable_and_hides_diagnostics(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("SERVE_FRONTEND", "1")
    monkeypatch.setattr(frontend_origin, "FRONTEND_DIST", _build_fixture_dist(tmp_path))

    with TestClient(app) as client:
        assert client.get("/health/live").status_code == 200
        assert client.get("/health/ready").status_code in {200, 503}
        assert client.get("/health").json() == {"status": "alive"}
        assert client.get("/health/").json() == {"status": "alive"}
        assert client.get("/docs").status_code == 403
        assert client.get("/openapi.json").status_code == 403
        assert client.get("/health/deep").status_code == 403
        assert client.get("/debug/keys").status_code == 403
        monkeypatch.setenv("PILOT_RELEASE_GATE", "1")
        assert client.post("/ask", json={}).status_code == 422
        assert client.post("/ask", json={"user_query": "Find a flight from Delhi to Tokyo"}).status_code == 401
        # An unknown API-looking path must not receive index.html.
        assert client.get("/ask/unknown").status_code in {404, 405}
