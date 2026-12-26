"""Offline coverage for durable price watches and in-app alert delivery."""

from datetime import datetime, timedelta

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import agents.database as database
import tools.price_tracker as tracker
from agents.database import Base
from tools.booking_handoff import Booking


def _db(tmp_path, monkeypatch):
    engine = create_engine(
        f"sqlite:///{tmp_path / 'watches.db'}",
        connect_args={"check_same_thread": False},
    )
    monkeypatch.setattr(database, "_engine", engine)
    monkeypatch.setattr(database, "_SessionLocal", sessionmaker(bind=engine, autoflush=False, autocommit=False))
    tracker._flight_data_cache.clear()
    Base.metadata.create_all(bind=engine)
    return engine


def _booking(owner="member-a"):
    return Booking(
        owner_principal_id=owner,
        status="HELD",
        flight={
            "origin": "DEL",
            "destination": "BOM",
            "date": "2031-01-05",
            "price_inr": 10000,
            "currency": "INR",
            "flight_no": "TA100",
        },
        expires_at=datetime.utcnow() + timedelta(days=1),
    )


def test_watch_survives_cache_miss_then_persists_one_deduplicated_alert(tmp_path, monkeypatch):
    _db(tmp_path, monkeypatch)
    db = database.SessionLocal()
    booking = _booking()
    db.add(booking)
    db.commit()
    db.refresh(booking)
    watch = tracker.create_price_watch(booking_id=booking.id, owner_principal_id="member-a")
    assert watch and watch["status"] == "ACTIVE"

    # A cold cache is a safe, durable no-op.
    first = tracker.refresh_price_watches(owner_principal_id="member-a", force=True)
    assert first["cache_miss"] == 1
    assert tracker.list_price_watches(owner_principal_id="member-a")[0]["last_result"] == "cache_miss"

    tracker._flight_data_cache[tracker._flight_data_cache_key("DEL", "BOM", "2031-01-05")] = {
        "cheapest_price": 9000,
        "cheapest_flight": {"flight_no": "TA100", "shareable_link": "https://example.invalid/booking"},
    }
    refreshed = tracker.refresh_price_watches(owner_principal_id="member-a", force=True)
    assert refreshed["checked"] == 1
    assert len(refreshed["alerts"]) == 1
    assert len(tracker.get_unacknowledged_alerts(owner_principal_id="member-a")) == 1

    # Re-checking the same cached fare does not create duplicate in-app alerts.
    duplicate = tracker.refresh_price_watches(owner_principal_id="member-a", force=True)
    assert duplicate["alerts"] == []
    assert len(tracker.get_unacknowledged_alerts(owner_principal_id="member-a")) == 1


def test_watch_owner_isolation_and_stop(tmp_path, monkeypatch):
    _db(tmp_path, monkeypatch)
    db = database.SessionLocal()
    booking = _booking(owner="member-a")
    db.add(booking)
    db.commit()
    db.refresh(booking)
    watch = tracker.create_price_watch(booking_id=booking.id, owner_principal_id="member-a")
    assert watch
    assert tracker.list_price_watches(owner_principal_id="member-b") == []
    assert tracker.stop_price_watch(watch_id=watch["id"], owner_principal_id="member-b") is False
    assert tracker.stop_price_watch(watch_id=watch["id"], owner_principal_id="member-a") is True
    assert tracker.list_price_watches(owner_principal_id="member-a") == []
    assert tracker.list_price_watches(owner_principal_id="member-a", include_stopped=True)[0]["status"] == "STOPPED"


def test_cold_cache_is_opt_in_and_provider_result_must_match_selected_flight(tmp_path, monkeypatch):
    _db(tmp_path, monkeypatch)
    db = database.SessionLocal()
    booking = _booking()
    db.add(booking)
    db.commit()
    db.refresh(booking)
    watch = tracker.create_price_watch(booking_id=booking.id, owner_principal_id="member-a")
    assert watch

    calls = []

    def forbidden(_watch):
        calls.append(True)
        raise AssertionError("provider polling must remain off by default")

    monkeypatch.setattr(tracker, "_poll_provider_for_watch", forbidden)
    cold = tracker.refresh_price_watches(owner_principal_id="member-a", force=True)
    assert cold["provider_polling"] is False
    assert cold["cache_miss"] == 1
    assert calls == []

    monkeypatch.setenv("PRICE_WATCH_PROVIDER_POLLING_ENABLED", "true")
    monkeypatch.setattr(
        tracker,
        "_poll_provider_for_watch",
        lambda _watch: {"price_inr": 9000, "flight_no": "TA100", "airline": "TestAir"},
    )
    refreshed = tracker.refresh_price_watches(owner_principal_id="member-a", force=True)
    assert refreshed["provider_polling"] is True
    assert refreshed["provider_attempted"] == 1
    assert refreshed["checked"] == 1
    assert len(refreshed["alerts"]) == 1


def test_cold_cache_never_alerts_for_a_different_flight(tmp_path, monkeypatch):
    _db(tmp_path, monkeypatch)
    db = database.SessionLocal()
    booking = _booking()
    db.add(booking)
    db.commit()
    db.refresh(booking)
    watch = tracker.create_price_watch(booking_id=booking.id, owner_principal_id="member-a")
    assert watch
    monkeypatch.setenv("PRICE_WATCH_PROVIDER_POLLING_ENABLED", "1")
    monkeypatch.setattr(
        tracker,
        "_poll_provider_for_watch",
        lambda _watch: {"_no_matching_flight": True},
    )
    result = tracker.refresh_price_watches(owner_principal_id="member-a", force=True)
    assert result["checked"] == 0
    assert result["no_match"] == 1
    assert result["alerts"] == []
    assert tracker.get_unacknowledged_alerts(owner_principal_id="member-a") == []


def test_provider_poll_uses_owner_context_and_exact_selected_identity(tmp_path, monkeypatch):
    _db(tmp_path, monkeypatch)
    db = database.SessionLocal()
    booking = _booking()
    db.add(booking)
    db.commit()
    db.refresh(booking)
    watch_payload = tracker.create_price_watch(booking_id=booking.id, owner_principal_id="member-a")
    assert watch_payload
    watch = tracker._claim_due_watch(watch_payload["id"], datetime.utcnow())
    assert watch is not None

    seen = {}

    async def fake_search(*args, **kwargs):
        from core.request_context import get_principal_id

        seen["principal"] = get_principal_id()
        seen["use_cache"] = kwargs["use_cache"]
        return ([{"flight_no": "TA100", "airline": "TestAir", "price_inr": 9100}], None)

    import tools.airline_api as airline_api

    monkeypatch.setattr(airline_api, "search_flights", fake_search)
    matched = tracker._poll_provider_for_watch(watch)
    assert matched["price_inr"] == 9100
    assert seen == {"principal": "member-a", "use_cache": False}
