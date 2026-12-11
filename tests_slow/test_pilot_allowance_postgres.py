"""PostgreSQL durability/concurrency proof for the provider allowances.

These tests deliberately require an explicit disposable PostgreSQL URL.  They
never contact a provider; the only side effect is clearing the two allowance
tables in that test database.

Run with, for example::

    POSTGRES_TEST_DATABASE_URL=postgresql+psycopg2://allowance_test:...@127.0.0.1:55432/allowance_test \
      venv/bin/python -m pytest tests_slow/test_pilot_allowance_postgres.py -q
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from urllib.parse import urlsplit

import pytest
from sqlalchemy import text

import agents.database as database
import core.pilot_allowance as pilot_allowance
import core.traveler_allowance as traveler_allowance
from core.request_context import reset_principal_id, set_principal_id


DATABASE_URL_ENV = "POSTGRES_TEST_DATABASE_URL"


def _month() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m")


def _is_safe_disposable_url(url: str) -> bool:
    """Allow destructive fixture cleanup only on an explicitly local test DB."""
    parsed = urlsplit(url.replace("postgresql+psycopg2://", "postgresql://", 1))
    host = (parsed.hostname or "").lower()
    database_name = parsed.path.lstrip("/").lower()
    return host in {"127.0.0.1", "localhost", "::1"} and any(
        marker in database_name for marker in ("test", "allowance", "disposable")
    )


@pytest.fixture()
def postgres_allowance_db(monkeypatch):
    url = os.getenv(DATABASE_URL_ENV)
    if not url:
        pytest.skip(f"set {DATABASE_URL_ENV} to an isolated disposable PostgreSQL database")
    if not url.startswith(("postgresql://", "postgresql+psycopg2://")):
        pytest.fail(f"{DATABASE_URL_ENV} must be a PostgreSQL SQLAlchemy URL")
    if not _is_safe_disposable_url(url):
        pytest.fail(
            f"{DATABASE_URL_ENV} must target localhost/127.0.0.1 and a database "
            "name containing test, allowance, or disposable; refusing cleanup"
        )

    # Keep this fixture independent from the normal TESTING SQLite fixture.
    monkeypatch.setenv("TESTING", "0")
    monkeypatch.setenv("TESTING_USE_PERSISTENT_DB", "1")
    database._engine = None
    database._SessionLocal = None
    engine, _ = database.init_engine_and_session(url)
    database.Base.metadata.create_all(bind=engine)
    with engine.begin() as connection:
        connection.execute(text("DELETE FROM traveler_provider_allowance"))
        connection.execute(text("DELETE FROM pilot_provider_allowance"))

    pilot_allowance._reset_state_for_tests()
    traveler_allowance._schema_ready = False
    try:
        yield engine
    finally:
        engine.dispose()
        database._engine = None
        database._SessionLocal = None
        pilot_allowance._reset_state_for_tests()
        traveler_allowance._schema_ready = False


def _reserve_for(principal: str) -> str:
    token = set_principal_id(principal)
    try:
        traveler_allowance.reserve_provider_attempt("flight_search")
        return "allowed"
    except (pilot_allowance.PilotAllowanceExceeded, traveler_allowance.TravelerAllowanceExceeded) as exc:
        return type(exc).__name__
    finally:
        reset_principal_id(token)


def _counts(engine):
    with engine.connect() as connection:
        pilot = connection.execute(
            text("SELECT attempts_used FROM pilot_provider_allowance WHERE month = :month"),
            {"month": _month()},
        ).scalar_one_or_none()
        travelers = dict(
            connection.execute(
                text(
                    "SELECT principal_id, attempts_used "
                    "FROM traveler_provider_allowance WHERE month = :month"
                ),
                {"month": _month()},
            ).all()
        )
    return pilot or 0, travelers


def test_postgres_concurrent_pilot_and_traveler_limits_are_exact(postgres_allowance_db, monkeypatch):
    """Concurrent workers accept exactly the pilot cap, bounded per traveler."""
    monkeypatch.setenv("PILOT_SERPAPI_MONTHLY_ATTEMPT_LIMIT", "5")
    monkeypatch.setenv("PILOT_TRAVELER_MONTHLY_ATTEMPT_LIMIT", "3")
    principals = ["traveler-a"] * 6 + ["traveler-b"] * 6

    with ThreadPoolExecutor(max_workers=len(principals)) as pool:
        outcomes = list(pool.map(_reserve_for, principals))

    assert outcomes.count("allowed") == 5
    pilot_used, travelers = _counts(postgres_allowance_db)
    assert pilot_used == 5
    assert set(travelers) == {"traveler-a", "traveler-b"}
    assert sorted(travelers.values()) == [2, 3]

    # A new engine (and therefore a new worker connection pool) sees
    # exactly the same accepted reservations.
    postgres_allowance_db.dispose()
    database._engine = None
    database._SessionLocal = None
    restarted_engine, _ = database.init_engine_and_session(os.environ[DATABASE_URL_ENV])
    try:
        assert _counts(restarted_engine) == (5, travelers)
    finally:
        restarted_engine.dispose()
        database._engine = None
        database._SessionLocal = None


def test_postgres_counter_survives_new_engine_and_failed_reservation_is_atomic(
    postgres_allowance_db, monkeypatch
):
    """A denied traveler reservation consumes neither ledger, including after restart."""
    monkeypatch.setenv("PILOT_SERPAPI_MONTHLY_ATTEMPT_LIMIT", "10")
    monkeypatch.setenv("PILOT_TRAVELER_MONTHLY_ATTEMPT_LIMIT", "1")

    assert _reserve_for("restartable") == "allowed"
    assert _reserve_for("restartable") == "TravelerAllowanceExceeded"
    assert _counts(postgres_allowance_db) == (1, {"restartable": 1})

    # Reopen through a fresh SQLAlchemy engine, simulating a new process.
    url = os.environ[DATABASE_URL_ENV]
    old_engine = postgres_allowance_db
    old_engine.dispose()
    database._engine = None
    database._SessionLocal = None
    new_engine, _ = database.init_engine_and_session(url)
    pilot_allowance._reset_state_for_tests()
    traveler_allowance._schema_ready = False
    try:
        assert _reserve_for("restartable") == "TravelerAllowanceExceeded"
        assert _counts(new_engine) == (1, {"restartable": 1})
    finally:
        new_engine.dispose()
        database._engine = None
        database._SessionLocal = None
