"""Opt-in PostgreSQL tests for the explicit pilot schema migration."""

from __future__ import annotations

import os
from urllib.parse import urlsplit

import pytest
from sqlalchemy import Column, Integer, Table, create_engine, inspect, text

from agents.database import Base
from core.pilot_schema_migrations import (
    CURRENT_VERSION,
    MIGRATION_TABLE,
    PilotSchemaMigrationError,
    migrate_pilot_schema,
)


URL_ENV = "POSTGRES_SCHEMA_MIGRATION_DATABASE_URL"


def _safe_url(value: str) -> bool:
    parsed = urlsplit(value.replace("postgresql+psycopg2://", "postgresql://", 1))
    return (parsed.hostname or "").lower() in {"localhost", "127.0.0.1", "::1"} and any(
        marker in parsed.path.lstrip("/").lower() for marker in ("schema_upgrade", "migration_test", "disposable")
    )


@pytest.fixture()
def migration_db():
    url = os.getenv(URL_ENV)
    if not url:
        pytest.skip(f"set {URL_ENV} to an isolated disposable PostgreSQL database")
    if not url.startswith(("postgresql://", "postgresql+psycopg2://")) or not _safe_url(url):
        pytest.fail(f"{URL_ENV} must target a local disposable PostgreSQL database")
    engine = create_engine(url, pool_pre_ping=True)
    if inspect(engine).get_table_names(schema="public"):
        engine.dispose()
        pytest.fail("refusing migration test against a non-empty public schema")
    try:
        yield engine
    finally:
        with engine.begin() as conn:
            for table in inspect(engine).get_table_names(schema="public"):
                conn.execute(text(f'DROP TABLE IF EXISTS "{table.replace(chr(34), chr(34) * 2)}" CASCADE'))
        engine.dispose()


def _pre_pilot(engine) -> None:
    with engine.begin() as conn:
        conn.execute(text("""CREATE TABLE session_history (
            id SERIAL PRIMARY KEY, user_id VARCHAR, created_at TIMESTAMP,
            user_query TEXT NOT NULL, agent_reasoning JSONB, tool_output JSONB,
            final_response TEXT)"""))
        conn.execute(text("""INSERT INTO session_history
            (user_id, created_at, user_query, final_response)
            VALUES ('legacy-user', CURRENT_TIMESTAMP, 'legacy query', 'legacy response')"""))
        conn.execute(text("""CREATE TABLE provider_key_states (
            id SERIAL PRIMARY KEY, provider VARCHAR(50) NOT NULL,
            key_name_fingerprint VARCHAR(64) NOT NULL,
            key_value_fingerprint VARCHAR(64) NOT NULL,
            is_exhausted BOOLEAN NOT NULL DEFAULT FALSE, searches_left INTEGER,
            last_checked_at TIMESTAMP, expected_reset_basis VARCHAR(64),
            expected_reset_at TIMESTAMP, last_error TEXT, last_reason VARCHAR(128),
            failure_classification VARCHAR(64), created_at TIMESTAMP NOT NULL,
            updated_at TIMESTAMP NOT NULL)"""))
        conn.execute(text("""INSERT INTO provider_key_states
            (provider, key_name_fingerprint, key_value_fingerprint, created_at, updated_at)
            VALUES ('legacy-provider', 'legacy-name', 'legacy-value', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)"""))


def test_fresh_database_gets_versioned_current_shape(migration_db):
    assert migrate_pilot_schema(migration_db) == CURRENT_VERSION
    assert MIGRATION_TABLE in inspect(migration_db).get_table_names()
    assert "meta" in {c["name"] for c in inspect(migration_db).get_columns("session_history")}


def test_late_registered_orm_table_is_not_treated_as_unknown(migration_db):
    """ORM models registered after migration-module import remain recognized."""
    table = Table(
        "late_registered_migration_test",
        Base.metadata,
        Column("id", Integer, primary_key=True),
    )
    try:
        assert migrate_pilot_schema(migration_db) == CURRENT_VERSION
        assert "late_registered_migration_test" in inspect(migration_db).get_table_names()
    finally:
        Base.metadata.remove(table)


def test_pre_pilot_rows_survive_and_missing_meta_is_added(migration_db):
    _pre_pilot(migration_db)
    assert migrate_pilot_schema(migration_db) == CURRENT_VERSION
    with migration_db.connect() as conn:
        assert conn.execute(text("SELECT user_id, user_query FROM session_history")).one() == ("legacy-user", "legacy query")
        assert conn.execute(text("SELECT provider FROM provider_key_states")).scalar_one() == "legacy-provider"
    session_columns = {c["name"] for c in inspect(migration_db).get_columns("session_history")}
    provider_columns = {c["name"] for c in inspect(migration_db).get_columns("provider_key_states")}
    assert "meta" in session_columns
    assert {"exhausted_until", "retry_after", "last_used_at", "state_meta"} <= provider_columns


def test_rerun_is_idempotent_and_unknown_state_fails_safely(migration_db):
    assert migrate_pilot_schema(migration_db) == CURRENT_VERSION
    assert migrate_pilot_schema(migration_db) == CURRENT_VERSION
    with migration_db.begin() as conn:
        conn.execute(text("CREATE TABLE unrelated_operator_table (id INTEGER)"))
    with pytest.raises(PilotSchemaMigrationError, match="unknown public tables"):
        migrate_pilot_schema(migration_db)


def test_version_one_upgrade_adds_member_tables_without_losing_rows(migration_db):
    """A previously stamped v1 database receives only the new member tables."""
    Base.metadata.create_all(bind=migration_db)
    with migration_db.begin() as conn:
        conn.execute(text("INSERT INTO session_history (user_id, user_query) VALUES ('v1-user', 'kept')"))
        conn.execute(text("DROP TABLE member_itineraries, member_preferences"))
        conn.execute(text(f"CREATE TABLE {MIGRATION_TABLE} (version INTEGER PRIMARY KEY, applied_at TIMESTAMP NOT NULL)"))
        conn.execute(text(f"INSERT INTO {MIGRATION_TABLE} (version, applied_at) VALUES (1, CURRENT_TIMESTAMP)"))

    assert migrate_pilot_schema(migration_db) == CURRENT_VERSION
    tables = set(inspect(migration_db).get_table_names())
    assert {"member_preferences", "member_itineraries"} <= tables
    with migration_db.connect() as conn:
        assert conn.execute(text("SELECT user_query FROM session_history WHERE user_id = 'v1-user'")).scalar_one() == "kept"


def test_version_two_upgrade_adds_account_and_price_watch_tables_without_losing_rows(migration_db):
    """A v2 pilot database receives the account and durable watch tables."""
    Base.metadata.create_all(bind=migration_db)
    with migration_db.begin() as conn:
        conn.execute(text("INSERT INTO session_history (user_id, user_query) VALUES ('v2-user', 'kept')"))
        conn.execute(text("DROP TABLE account_tokens, account_sessions, accounts, price_watches, price_drop_alerts, price_snapshots"))
        conn.execute(text(f"CREATE TABLE {MIGRATION_TABLE} (version INTEGER PRIMARY KEY, applied_at TIMESTAMP NOT NULL)"))
        conn.execute(text(f"INSERT INTO {MIGRATION_TABLE} (version, applied_at) VALUES (2, CURRENT_TIMESTAMP)"))

    assert migrate_pilot_schema(migration_db) == CURRENT_VERSION
    tables = set(inspect(migration_db).get_table_names())
    assert {"accounts", "account_sessions", "account_tokens", "price_watches", "price_drop_alerts", "price_snapshots"} <= tables
    with migration_db.connect() as conn:
        assert conn.execute(text("SELECT user_query FROM session_history WHERE user_id = 'v2-user'")).scalar_one() == "kept"


def test_incomplete_existing_table_is_not_stamped(migration_db):
    with migration_db.begin() as conn:
        conn.execute(text("CREATE TABLE provider_state_overrides (id SERIAL PRIMARY KEY)"))
    with pytest.raises(PilotSchemaMigrationError, match="missing ORM columns"):
        migrate_pilot_schema(migration_db)
    assert MIGRATION_TABLE not in inspect(migration_db).get_table_names()


def test_forged_current_version_with_missing_column_is_rejected(migration_db):
    Base.metadata.create_all(bind=migration_db)
    with migration_db.begin() as conn:
        conn.execute(text("ALTER TABLE session_history DROP COLUMN meta"))
        conn.execute(text(f"CREATE TABLE {MIGRATION_TABLE} (version INTEGER PRIMARY KEY, applied_at TIMESTAMP NOT NULL)"))
        conn.execute(text(f"INSERT INTO {MIGRATION_TABLE} (version, applied_at) VALUES ({CURRENT_VERSION}, CURRENT_TIMESTAMP)"))
    with pytest.raises(PilotSchemaMigrationError, match="missing ORM columns"):
        migrate_pilot_schema(migration_db)
