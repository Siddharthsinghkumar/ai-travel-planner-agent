"""Proof of the current initializer against a synthetic pre-pilot PostgreSQL DB.

This is intentionally a slow, opt-in test.  It only runs when
``POSTGRES_SCHEMA_UPGRADE_DATABASE_URL`` points at a local database whose name
explicitly says it is disposable.  No provider, LLM, or network API is used.

Run with::

    POSTGRES_SCHEMA_UPGRADE_DATABASE_URL=postgresql+psycopg2://...@127.0.0.1:55433/schema_upgrade_test \
      venv/bin/python -m pytest tests_slow/test_pilot_schema_upgrade.py -q
"""

from __future__ import annotations

import os
from urllib.parse import urlsplit

import pytest
from sqlalchemy import inspect, text

import agents.database as database


DATABASE_URL_ENV = "POSTGRES_SCHEMA_UPGRADE_DATABASE_URL"
_PILOT_TABLES = {
    "pilot_provider_allowance",
    "traveler_provider_allowance",
    "pilot_analytics_daily",
    "provider_state_overrides",
    "background_jobs",
}


def _is_safe_disposable_url(url: str) -> bool:
    """Allow DDL/cleanup only for an explicitly local disposable database."""
    parsed = urlsplit(url.replace("postgresql+psycopg2://", "postgresql://", 1))
    host = (parsed.hostname or "").lower()
    database_name = parsed.path.lstrip("/").lower()
    return host in {"127.0.0.1", "localhost", "::1"} and any(
        marker in database_name
        for marker in ("schema_upgrade", "migration_test", "disposable")
    )


@pytest.fixture()
def schema_upgrade_db(monkeypatch):
    url = os.getenv(DATABASE_URL_ENV)
    if not url:
        pytest.skip(f"set {DATABASE_URL_ENV} to an isolated disposable PostgreSQL database")
    if not url.startswith(("postgresql://", "postgresql+psycopg2://")):
        pytest.fail(f"{DATABASE_URL_ENV} must be a PostgreSQL SQLAlchemy URL")
    if not _is_safe_disposable_url(url):
        pytest.fail(
            f"{DATABASE_URL_ENV} must target localhost/127.0.0.1 and a database name "
            "containing schema_upgrade, migration_test, or disposable; refusing DDL/cleanup"
        )

    monkeypatch.setenv("TESTING", "0")
    monkeypatch.setenv("TESTING_USE_PERSISTENT_DB", "1")
    database._engine = None
    database._SessionLocal = None
    engine, _ = database.init_engine_and_session(url)
    baseline_tables = set(inspect(engine).get_table_names(schema="public"))
    if baseline_tables:
        engine.dispose()
        database._engine = None
        database._SessionLocal = None
        pytest.fail(
            f"{DATABASE_URL_ENV} public schema is not empty; refusing DDL/cleanup "
            f"(found tables: {sorted(baseline_tables)!r})"
        )
    try:
        yield engine
    finally:
        # Drop only tables created after the confirmed-empty baseline.  Deriving
        # this set avoids deleting an unrelated table if setup fails or the
        # fixture is ever reused with a non-empty database.
        with engine.begin() as connection:
            created_tables = set(inspect(engine).get_table_names(schema="public")) - baseline_tables
            for table in sorted(created_tables):
                quoted_table = table.replace('"', '""')
                connection.execute(text(f'DROP TABLE IF EXISTS "{quoted_table}" CASCADE'))
        engine.dispose()
        database._engine = None
        database._SessionLocal = None


def _create_pre_pilot_schema(engine) -> None:
    """Create representative old tables, including a deliberately old column set."""
    with engine.begin() as connection:
        connection.execute(
            text(
                """
                CREATE TABLE session_history (
                    id SERIAL PRIMARY KEY,
                    user_id VARCHAR,
                    created_at TIMESTAMP,
                    user_query TEXT NOT NULL,
                    agent_reasoning JSONB,
                    tool_output JSONB,
                    final_response TEXT
                )
                """
            )
        )
        connection.execute(
            text(
                """
                INSERT INTO session_history
                    (user_id, created_at, user_query, final_response)
                VALUES ('synthetic-legacy-user', CURRENT_TIMESTAMP,
                        'synthetic legacy query', 'synthetic legacy response')
                """
            )
        )
        # This table predates the columns handled by the current narrow
        # compatibility helper.  It demonstrates a partial, not general,
        # upgrade path.
        connection.execute(
            text(
                """
                CREATE TABLE provider_key_states (
                    id SERIAL PRIMARY KEY,
                    provider VARCHAR(50) NOT NULL,
                    key_name_fingerprint VARCHAR(64) NOT NULL,
                    key_value_fingerprint VARCHAR(64) NOT NULL,
                    is_exhausted BOOLEAN NOT NULL DEFAULT FALSE,
                    searches_left INTEGER,
                    last_checked_at TIMESTAMP,
                    expected_reset_basis VARCHAR(64),
                    expected_reset_at TIMESTAMP,
                    last_error TEXT,
                    last_reason VARCHAR(128),
                    failure_classification VARCHAR(64),
                    created_at TIMESTAMP NOT NULL,
                    updated_at TIMESTAMP NOT NULL
                )
                """
            )
        )
        connection.execute(
            text(
                """
                INSERT INTO provider_key_states
                    (provider, key_name_fingerprint, key_value_fingerprint,
                     created_at, updated_at)
                VALUES ('synthetic-provider', 'synthetic-key-name',
                        'synthetic-key-value', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
                """
            )
        )


def test_current_initializer_preserves_legacy_rows_and_creates_pilot_tables(schema_upgrade_db):
    """An old DB survives initialization, while the pilot tables are created."""
    _create_pre_pilot_schema(schema_upgrade_db)

    database.init_db()
    inspector = inspect(schema_upgrade_db)
    tables = set(inspector.get_table_names())
    assert _PILOT_TABLES <= tables

    with schema_upgrade_db.connect() as connection:
        assert connection.execute(
            text("SELECT user_id, user_query FROM session_history")
        ).one() == ("synthetic-legacy-user", "synthetic legacy query")
        assert connection.execute(
            text("SELECT provider FROM provider_key_states")
        ).scalar_one() == "synthetic-provider"

    # The helper does upgrade these four known columns, proving that the test
    # observed the current compatibility behavior rather than only table creation.
    provider_columns = {column["name"] for column in inspector.get_columns("provider_key_states")}
    assert {"exhausted_until", "retry_after", "last_used_at", "state_meta"} <= provider_columns


def test_initializer_reports_general_migration_gap_for_existing_table(schema_upgrade_db):
    """create_all does not add a newly declared column to an existing table."""
    _create_pre_pilot_schema(schema_upgrade_db)
    database.init_db()

    existing = {column["name"] for column in inspect(schema_upgrade_db).get_columns("session_history")}
    declared = {column.name for column in database.SessionHistory.__table__.columns}
    missing = sorted(declared - existing)

    # ``meta`` is deliberately absent from the synthetic pre-pilot table.  The
    # assertion is a durable warning that a real migration framework is still
    # required for arbitrary schema changes.
    assert missing == ["meta"]
