"""Fixture-only invited-traveler allowance checks; no provider traffic."""
from concurrent.futures import ThreadPoolExecutor

import pytest
from sqlalchemy import text

from agents import database
from core.pilot_allowance import PilotAllowanceExceeded
from core.request_context import set_principal_id, reset_principal_id
from core.traveler_allowance import TravelerAllowanceExceeded, reserve_provider_attempt


@pytest.fixture()
def allowance_db(monkeypatch, tmp_path):
    monkeypatch.setenv("TESTING", "1")
    monkeypatch.setenv("TESTING_USE_PERSISTENT_DB", "1")
    monkeypatch.setenv("PILOT_TRAVELER_MONTHLY_ATTEMPT_LIMIT", "2")
    monkeypatch.setenv("PILOT_SERPAPI_MONTHLY_ATTEMPT_LIMIT", "10")
    database._engine = None
    database._SessionLocal = None
    path = tmp_path / "traveler-allowance.sqlite"
    database.init_engine_and_session(f"sqlite:///{path}")
    database.Base.metadata.create_all(bind=database.get_engine())
    import core.traveler_allowance as module
    module._schema_ready = False
    yield path
    database._engine = None
    database._SessionLocal = None


def _reserve(principal):
    token = set_principal_id(principal)
    try:
        reserve_provider_attempt("flight_search")
        return "allowed"
    except TravelerAllowanceExceeded:
        return "traveler_denied"
    except PilotAllowanceExceeded:
        return "pilot_denied"
    finally:
        reset_principal_id(token)


def _counts():
    session = database.SessionLocal()
    try:
        pilot = session.execute(text("SELECT attempts_used FROM pilot_provider_allowance")).scalar_one_or_none()
        traveler = session.execute(text("SELECT attempts_used FROM traveler_provider_allowance")).scalar_one_or_none()
        return pilot or 0, traveler or 0
    finally:
        session.close()


def test_two_attempts_then_traveler_denied_without_provider(allowance_db):
    assert _reserve("invited_traveler") == "allowed"
    assert _reserve("invited_traveler") == "allowed"
    assert _reserve("invited_traveler") == "traveler_denied"
    assert _counts() == (2, 2)


def test_concurrent_requests_are_atomic(allowance_db):
    with ThreadPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(lambda _: _reserve("concurrent"), range(8)))
    assert outcomes.count("allowed") == 2
    assert _counts() == (2, 2)


def test_restart_preserves_monthly_counter(allowance_db):
    assert _reserve("restartable") == "allowed"
    path = allowance_db
    database._engine = None
    database._SessionLocal = None
    import core.traveler_allowance as module
    module._schema_ready = False
    database.init_engine_and_session(f"sqlite:///{path}")
    assert _reserve("restartable") == "allowed"
    assert _reserve("restartable") == "traveler_denied"


def test_guest_delegates_to_pilot_only(allowance_db, monkeypatch):
    monkeypatch.delenv("PILOT_TRAVELER_MONTHLY_ATTEMPT_LIMIT", raising=False)
    assert _reserve(None) == "allowed"
    assert _counts() == (1, 0)


def test_allowance_metrics_have_no_principal_label(allowance_db):
    _reserve("metric-check")
    from prometheus_client import generate_latest

    assert b"principal" not in generate_latest()


def test_authenticated_ask_returns_traveler_429_without_provider(client, allowance_db, monkeypatch):
    monkeypatch.setenv("AUTH_BEARER_TOKENS", "invited_traveler:fixture-token")

    async def fake_plan_trip(*_args, **_kwargs):
        reserve_provider_attempt("flight_search")
        return {"top_flights": [{"flight_no": "FX 1"}], "result_status": "success"}

    monkeypatch.setattr("api.app.planner_agent.plan_trip", fake_plan_trip)
    headers = {"Authorization": "Bearer fixture-token"}
    assert client.post("/ask", json={"date": "2030-06-01", "user_query": "DEL to BOM one"}, headers=headers).status_code == 200
    assert client.post("/ask", json={"date": "2030-06-01", "user_query": "DEL to BOM two"}, headers=headers).status_code == 200
    denied = client.post("/ask", json={"date": "2030-06-01", "user_query": "DEL to BOM three"}, headers=headers)
    assert denied.status_code == 429
    assert denied.json()["error"] == "traveler_provider_allowance_exceeded"
    assert denied.json()["allowance"]["reset_at"]


def test_authenticated_handoff_returns_traveler_429_without_provider(client, allowance_db, monkeypatch):
    monkeypatch.setenv("AUTH_BEARER_TOKENS", "invited_traveler:fixture-token")
    import tools.booking_handoff as booking_handoff

    async def fake_build(**_kwargs):
        reserve_provider_attempt("booking_lookup")
        return {"status": "booking_ready", "reason": "fixture", "source": "fixture", "url": "https://example.test/book"}

    monkeypatch.setattr(booking_handoff, "build_booking_handoff_url", fake_build)
    payload = {
        "flight": {"booking_token": "fixture-token"},
        "origin": "DEL", "destination": "BOM", "depart_date": "2030-06-01", "passengers": 1,
    }
    headers = {"Authorization": "Bearer fixture-token"}
    assert client.post("/booking/handoff/resolve", json=payload, headers=headers).status_code == 200
    assert client.post("/booking/handoff/resolve", json=payload, headers=headers).status_code == 200
    denied = client.post("/booking/handoff/resolve", json=payload, headers=headers)
    assert denied.status_code == 429
    assert denied.json()["detail"]["error"] == "traveler_provider_allowance_exceeded"
    assert denied.json()["detail"]["reset_at"]


def test_authenticated_stream_uses_principal_context(client, allowance_db, monkeypatch):
    monkeypatch.setenv("AUTH_BEARER_TOKENS", "invited_traveler:fixture-token")
    monkeypatch.setenv("PILOT_TRAVELER_MONTHLY_ATTEMPT_LIMIT", "0")

    async def fake_plan_trip(*_args, **kwargs):
        reserve_provider_attempt("flight_search")
        async def stream():
            yield "unreachable"
        return stream()

    monkeypatch.setattr("api.app.planner_agent.plan_trip", fake_plan_trip)
    response = client.post(
        "/ask?stream=true",
        json={"date": "2030-06-01", "user_query": "DEL to BOM stream"},
        headers={"Authorization": "Bearer fixture-token"},
    )
    assert response.status_code == 200
    assert "traveler_provider_allowance_exceeded" in response.text
    assert "reset_at" in response.text
