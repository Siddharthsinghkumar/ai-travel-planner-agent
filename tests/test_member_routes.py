"""Focused persistence/authz checks for the invited pilot member resources."""

from __future__ import annotations

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import agents.database as database
from agents.database import Base
from api.app import app
from core.auth import AuthenticatedPrincipal, get_current_principal


def _member_db(tmp_path, monkeypatch):
    engine = create_engine(
        f"sqlite:///{tmp_path / 'member.db'}",
        connect_args={"check_same_thread": False},
        pool_pre_ping=True,
    )
    monkeypatch.setattr(database, "_engine", engine)
    monkeypatch.setattr(database, "_SessionLocal", sessionmaker(bind=engine, autocommit=False, autoflush=False))
    Base.metadata.create_all(bind=engine)
    return engine


def _as(principal_id):
    return lambda: AuthenticatedPrincipal(principal_id=principal_id, auth_source="test")


def test_member_resources_require_auth(monkeypatch, client):
    monkeypatch.setattr("core.auth._is_auth_disabled", lambda: False)
    app.dependency_overrides.pop(get_current_principal, None)

    response = client.get("/me/preferences")

    assert response.status_code == 401


def test_preferences_partial_update_and_restart(tmp_path, monkeypatch, client):
    engine = _member_db(tmp_path, monkeypatch)
    app.dependency_overrides[get_current_principal] = _as("member-a")
    try:
        assert client.get("/me/preferences").json()["display_name"] is None
        saved = client.put("/me/preferences", json={"display_name": "Sid", "travel_style": "Alpine Sanctuary"})
        assert saved.status_code == 200
        assert saved.json()["travel_style"] == "Alpine Sanctuary"

        updated = client.put("/me/preferences", json={"display_name": None})
        assert updated.status_code == 200
        assert updated.json()["display_name"] is None
        assert updated.json()["travel_style"] == "Alpine Sanctuary"

        engine.dispose()
        new_engine = create_engine(f"sqlite:///{tmp_path / 'member.db'}", connect_args={"check_same_thread": False})
        monkeypatch.setattr(database, "_engine", new_engine)
        monkeypatch.setattr(database, "_SessionLocal", sessionmaker(bind=new_engine, autocommit=False, autoflush=False))
        assert client.get("/me/preferences").json()["travel_style"] == "Alpine Sanctuary"
    finally:
        app.dependency_overrides.pop(get_current_principal, None)


def test_itinerary_owner_isolation_validation_dedup_and_delete(tmp_path, monkeypatch, client):
    engine = _member_db(tmp_path, monkeypatch)
    app.dependency_overrides[get_current_principal] = _as("member-a")
    itinerary = {
        "title": "Delhi to Milan",
        "origin": "DEL",
        "destination": "MXP",
        "start_date": "2027-01-10",
        "segments": [{"airline": "Air France", "flight_no": "AF123", "origin": "DEL", "destination": "MXP"}],
    }
    try:
        first = client.post("/me/itineraries", json=itinerary)
        duplicate = client.post("/me/itineraries", json=itinerary)
        assert first.status_code == 201
        assert duplicate.status_code == 201
        assert duplicate.json()["id"] == first.json()["id"]
        assert len(client.get("/me/itineraries").json()) == 1

        assert client.post("/me/itineraries", json={**itinerary, "segments": [{"booking_token": "secret"}]}).status_code == 422
        assert client.post("/me/itineraries", json={**itinerary, "notes": "https://provider.example"}).status_code == 422
        assert client.post("/me/itineraries", json={**itinerary, "unexpected": "nope"}).status_code == 422

        app.dependency_overrides[get_current_principal] = _as("member-b")
        assert client.get("/me/itineraries").json() == []
        assert client.delete(f"/me/itineraries/{first.json()['id']}").status_code == 204
        app.dependency_overrides[get_current_principal] = _as("member-a")
        assert len(client.get("/me/itineraries").json()) == 1
        assert client.delete(f"/me/itineraries/{first.json()['id']}").status_code == 204
        assert client.get("/me/itineraries").json() == []
    finally:
        app.dependency_overrides.pop(get_current_principal, None)
        engine.dispose()
