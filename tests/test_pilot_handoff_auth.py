"""Order 4 local proof: invited traveler resolves a fixture flight; guest is denied.

Uses the existing static-bearer principal seam (AUTH_BEARER_TOKENS). The provider
resolver is replaced with a fixture, so this check makes zero provider calls.
"""

from __future__ import annotations

import pytest

import tools.booking_handoff as booking_handoff

INVITE_TOKEN = "fake-pilot-invite-token-not-real"
INVITED_PRINCIPAL = "invited_traveler"

FIXTURE_FLIGHT = {
    "airline": "Synthetic Air",
    "flight_no": "SA 204",
    "departure_time": "08:30",
    "arrival_time": "14:10",
    "price_inr": 28400,
    "duration_min": 580,
    "stops": 1,
    "baggage": "1 cabin bag",
    "date": "2027-04-12",
    "booking_token": "synthetic-booking-token-sa204",
}

FIXTURE_READY_HANDOFF = {
    "status": "booking_ready",
    "reason": "resolved_booking_token",
    "source": "booking_token",
    "url": "https://airline.example/checkout/sa204",
    "booking_exit_quality": "booking_ready",
    "provider": "synthetic_provider",
}

RESOLVE_PAYLOAD = {
    "flight": FIXTURE_FLIGHT,
    "origin": "DEL",
    "destination": "FCO",
    "depart_date": "2027-04-12",
    "passengers": 1,
}


@pytest.fixture
def invite_auth(monkeypatch):
    for name in (
        "AUTH_DISABLE",
        "AUTH_TOKEN",
        "AUTH_BEARER_TOKENS",
        "AUTH_BEARER_TOKENS_JSON",
        "AUTH_DEFAULT_PRINCIPAL_ID",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AUTH_BEARER_TOKENS", f"{INVITED_PRINCIPAL}:{INVITE_TOKEN}")
    return INVITE_TOKEN


@pytest.fixture
def fixture_resolver(monkeypatch):
    calls = {"resolver": 0, "provider": 0}

    async def fake_build_booking_handoff_url(**_kwargs):
        calls["resolver"] += 1
        return dict(FIXTURE_READY_HANDOFF)

    async def forbidden_provider(*_args, **_kwargs):
        calls["provider"] += 1
        raise AssertionError("provider resolution must not run in this check")

    monkeypatch.setattr(booking_handoff, "build_booking_handoff_url", fake_build_booking_handoff_url)
    monkeypatch.setattr(booking_handoff, "resolve_booking_token_with_details", forbidden_provider)
    monkeypatch.setattr(booking_handoff, "patch_booking_handoff_url", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(booking_handoff, "get_persisted_handoff_url_for_flight", lambda *_args, **_kwargs: None)
    return calls


def test_guest_is_denied_without_resolving(client, invite_auth, fixture_resolver):
    response = client.post("/booking/handoff/resolve", json=RESOLVE_PAYLOAD)

    assert response.status_code == 401
    detail = response.json()["detail"]
    assert detail["error"] == "booking_handoff_auth_required"
    assert fixture_resolver["resolver"] == 0
    assert fixture_resolver["provider"] == 0


def test_invited_traveler_resolves_same_fixture_flight(client, invite_auth, fixture_resolver):
    response = client.post(
        "/booking/handoff/resolve",
        json=RESOLVE_PAYLOAD,
        headers={"Authorization": f"Bearer {invite_auth}"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["handoff_url"] == FIXTURE_READY_HANDOFF["url"]
    assert body["auth_mode"] == "authenticated_token"
    assert body["owner_principal_id"] == INVITED_PRINCIPAL
    assert fixture_resolver["resolver"] == 1
    assert fixture_resolver["provider"] == 0


def test_booking_route_returns_clear_allowance_error(client, invite_auth, monkeypatch):
    from core.pilot_allowance import PilotAllowanceExceeded

    async def _raise(_req):
        raise PilotAllowanceExceeded(
            operation="booking_lookup",
            month="2026-12",
            limit=2,
            used=2,
            reset_at="2027-01-01T00:00:00+00:00",
        )

    monkeypatch.setattr(
        "api.services_booking_tracking._resolve_handoff_detail_coalesced",
        _raise,
    )

    response = client.post(
        "/booking/handoff/resolve",
        json=RESOLVE_PAYLOAD,
        headers={"Authorization": f"Bearer {invite_auth}"},
    )

    assert response.status_code == 429
    detail = response.json()["detail"]
    assert detail["error"] == "pilot_provider_allowance_exceeded"
    assert detail["limit"] == 2
    assert response.headers.get("Retry-After")
