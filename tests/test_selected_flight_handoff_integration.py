"""Keyless integration proof for selecting a non-first flight before handoff.

The mounted API route and booking-handoff normalizer are real.  Only the
external provider resolver is replaced with a deterministic transport fixture.
"""

import pytest
import httpx
import contextlib

import tools.booking_handoff as booking_handoff


INVITE = "fake-selected-flight-invite"
FLIGHTS = [
    {"airline": "Fixture Air", "flight_no": "FA101", "departure_time": "07:00", "arrival_time": "10:00", "price_inr": 10000, "date": "2027-05-11", "booking_token": "token-first"},
    {"airline": "Fixture Air", "flight_no": "FA202", "departure_time": "12:30", "arrival_time": "15:30", "price_inr": 12000, "date": "2027-05-11", "booking_token": "token-second"},
]


@pytest.fixture
def invite(monkeypatch):
    monkeypatch.delenv("AUTH_DISABLE", raising=False)
    monkeypatch.setenv("AUTH_BEARER_TOKENS", f"selected_traveler:{INVITE}")


class _FixtureKeys:
    @contextlib.asynccontextmanager
    async def reserve_key(self, _service, *, wait_timeout):
        yield 0, "fake-provider-key"

    async def record_usage(self, _service, _index):
        return None


class _FixtureProvider:
    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    async def get(self, url, *, params, timeout):
        self.calls.append((url, params))
        return httpx.Response(200, json=self.payload, request=httpx.Request("GET", url))


def test_non_first_selected_flight_keeps_route_date_token_and_returns_link(client, invite, monkeypatch):
    provider = _FixtureProvider({"booking_options": [{"link": "https://airline.example/book/token-second"}]})
    monkeypatch.setattr(booking_handoff, "api_key_manager", _FixtureKeys())
    monkeypatch.setattr(booking_handoff, "_get_booking_http_client", lambda: provider)
    selected = FLIGHTS[1]
    response = client.post("/booking/handoff/resolve", json={"flight": selected, "origin": "DEL", "destination": "FCO", "depart_date": selected["date"], "passengers": 1}, headers={"Authorization": f"Bearer {INVITE}"})
    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["handoff_url"] == "https://airline.example/book/token-second"
    assert len(provider.calls) == 1
    _, params = provider.calls[0]
    assert params["booking_token"] == "token-second"
    assert params["departure_id"] == "DEL"
    assert params["arrival_id"] == "FCO"
    assert params["outbound_date"] == "2027-05-11"


def test_selected_flight_without_provider_link_returns_unavailable(client, invite, monkeypatch):
    provider = _FixtureProvider({"booking_options": []})
    monkeypatch.setattr(booking_handoff, "api_key_manager", _FixtureKeys())
    monkeypatch.setattr(booking_handoff, "_get_booking_http_client", lambda: provider)
    unavailable_flight = {**FLIGHTS[1], "booking_token": "token-second-unavailable"}
    response = client.post("/booking/handoff/resolve", json={"flight": unavailable_flight, "origin": "DEL", "destination": "FCO", "depart_date": "2027-05-11", "passengers": 1}, headers={"Authorization": f"Bearer {INVITE}"})
    assert response.status_code == 200
    body = response.json()
    assert body["success"] is False
    assert body["handoff_url"] is None
    assert body["booking_handoff"]["status"] == "unavailable"
