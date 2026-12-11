"""Focused fail-closed tests for static bearer invite authentication."""

from __future__ import annotations

import pytest

from core.auth import _resolve_principal_for_token, _tokens_from_csv


def test_duplicate_csv_token_for_different_principals_is_rejected():
    assert _tokens_from_csv("traveler-a:shared-token,traveler-b:shared-token") == {}


def test_malformed_csv_token_with_separator_is_rejected():
    assert _tokens_from_csv("traveler-a:token:with-separator") == {}


def test_duplicate_token_across_config_sources_is_rejected(monkeypatch):
    monkeypatch.setenv("AUTH_BEARER_TOKENS_JSON", '{"traveler-a": "shared-token"}')
    monkeypatch.setenv("AUTH_BEARER_TOKENS", "traveler-b:shared-token")
    monkeypatch.delenv("AUTH_TOKEN", raising=False)

    assert _resolve_principal_for_token("shared-token") is None


def test_token_replacement_and_revocation_take_effect_without_restart(monkeypatch):
    monkeypatch.delenv("AUTH_BEARER_TOKENS_JSON", raising=False)
    monkeypatch.delenv("AUTH_TOKEN", raising=False)
    monkeypatch.setenv("AUTH_BEARER_TOKENS", "traveler-a:old-token")
    assert _resolve_principal_for_token("old-token") == "traveler-a"

    monkeypatch.setenv("AUTH_BEARER_TOKENS", "traveler-a:new-token")
    assert _resolve_principal_for_token("old-token") is None
    assert _resolve_principal_for_token("new-token") == "traveler-a"


@pytest.mark.parametrize("header", ["Bearer", "Basic credentials", "Bearer invalid-token"])
def test_malformed_or_unknown_authorization_is_denied_before_handoff(client, monkeypatch, header):
    monkeypatch.delenv("AUTH_DISABLE", raising=False)
    monkeypatch.setenv("AUTH_BEARER_TOKENS", "traveler-a:valid-token")
    monkeypatch.delenv("AUTH_BEARER_TOKENS_JSON", raising=False)
    monkeypatch.delenv("AUTH_TOKEN", raising=False)
    called = False

    async def forbidden_service(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError("handoff service must not run for rejected auth")

    monkeypatch.setattr("api.services_booking_tracking.booking_resolve_handoff", forbidden_service)
    response = client.post(
        "/booking/handoff/resolve",
        json={"origin": "DEL", "destination": "FCO", "depart_date": "2027-04-12"},
        headers={"Authorization": header},
    )

    assert response.status_code == 401
    assert called is False
