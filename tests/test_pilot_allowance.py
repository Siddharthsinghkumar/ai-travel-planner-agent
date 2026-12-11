import threading
from datetime import datetime, timezone

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

import agents.database as db
import core.pilot_allowance as allowance


def _month() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m")


def test_unset_limit_preserves_current_behavior(monkeypatch):
    monkeypatch.delenv(allowance.LIMIT_ENV, raising=False)

    for _ in range(3):
        allowance.reserve_pilot_attempt("flight_search")

    assert allowance._configured_limit() is None


def test_limit_two_denies_third_attempt(pilot_allowance_db):
    allowance.reserve_pilot_attempt("flight_search")
    allowance.reserve_pilot_attempt("booking_lookup")

    with pytest.raises(allowance.PilotAllowanceExceeded) as exc_info:
        allowance.reserve_pilot_attempt("health_probe")

    exc = exc_info.value
    assert exc.limit == 2
    assert exc.used >= 2
    assert exc.public_payload()["error"] == "pilot_provider_allowance_exceeded"
    assert exc.retry_after_seconds() >= 1


def test_concurrent_reservations_never_exceed_limit(pilot_allowance_db):
    results = []
    barrier = threading.Barrier(10)

    def worker():
        barrier.wait()
        try:
            allowance.reserve_pilot_attempt("flight_search")
            results.append(True)
        except allowance.PilotAllowanceExceeded:
            results.append(False)

    threads = [threading.Thread(target=worker) for _ in range(10)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sum(results) == 2

    engine, _ = pilot_allowance_db
    with engine.connect() as conn:
        used = conn.execute(
            text("SELECT attempts_used FROM pilot_provider_allowance WHERE month = :month"),
            {"month": _month()},
        ).scalar_one()
    assert used == 2


def test_restart_preserves_persisted_counter(pilot_allowance_db, monkeypatch):
    engine, db_path = pilot_allowance_db
    allowance.reserve_pilot_attempt("flight_search")
    allowance.reserve_pilot_attempt("flight_search")
    engine.dispose()

    new_engine = create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False, "timeout": 30},
        pool_pre_ping=True,
    )
    new_session = sessionmaker(bind=new_engine, autocommit=False, autoflush=False)
    monkeypatch.setattr(db, "_engine", new_engine)
    monkeypatch.setattr(db, "_SessionLocal", new_session)
    allowance._reset_state_for_tests()

    try:
        with pytest.raises(allowance.PilotAllowanceExceeded):
            allowance.reserve_pilot_attempt("health_probe")
    finally:
        new_engine.dispose()
