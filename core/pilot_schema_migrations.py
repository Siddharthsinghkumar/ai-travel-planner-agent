"""Explicit, operator-run PostgreSQL schema migration for the pilot.

This module is deliberately not imported by application startup.  Call
``migrate_pilot_schema(engine)`` from an operator-reviewed command (or run the
module with ``--confirm-pilot-migration``).  The migration is transactional,
versioned, and refuses an unknown schema state before changing user tables.
"""

from __future__ import annotations

import argparse
import logging
from typing import Any

from sqlalchemy import Engine, inspect, text

from agents.database import Base, get_engine
# Register the durable price-watch tables in the migration metadata. Importing
# the model module performs no provider calls; it only declares SQLAlchemy
# tables so v3 can create and validate them alongside account state.
from tools.price_tracker import PriceDropAlert, PriceSnapshot, PriceWatch  # noqa: F401

logger = logging.getLogger(__name__)

MIGRATION_TABLE = "pilot_schema_migrations"
CURRENT_VERSION = 3
_LEGACY_REQUIRED = {
    "session_history": {"id", "user_id", "created_at", "user_query", "agent_reasoning", "tool_output", "final_response"},
    "provider_key_states": {
        "id", "provider", "key_name_fingerprint", "key_value_fingerprint", "is_exhausted",
        "searches_left", "last_checked_at", "expected_reset_basis", "expected_reset_at",
        "last_error", "last_reason", "failure_classification", "created_at", "updated_at",
    },
}


class PilotSchemaMigrationError(RuntimeError):
    """Raised when migration cannot prove that the database is a known state."""


def _public_tables(connection: Any) -> set[str]:
    return set(inspect(connection).get_table_names(schema="public"))


def _columns(connection: Any, table: str) -> set[str]:
    return {str(column["name"]) for column in inspect(connection).get_columns(table, schema="public")}


def _ensure_version_table(connection: Any) -> None:
    connection.execute(
        text(
            f"""CREATE TABLE IF NOT EXISTS {MIGRATION_TABLE} (
                version INTEGER PRIMARY KEY,
                applied_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
            )"""
        )
    )


def _read_version(connection: Any) -> int:
    rows = connection.execute(text(f"SELECT version FROM {MIGRATION_TABLE} ORDER BY version")).scalars().all()
    if len(rows) > 1:
        raise PilotSchemaMigrationError("pilot schema has multiple migration rows; refusing ambiguous state")
    version = int(rows[0]) if rows else 0
    if version < 0 or version > CURRENT_VERSION:
        raise PilotSchemaMigrationError(f"unsupported pilot schema version {version}")
    return version


def _validate_known_state(connection: Any, tables: set[str]) -> None:
    # Models can be imported after this module (and therefore after module
    # import-time metadata snapshots are created).  Resolve the known set at
    # validation time so late-registered ORM tables are still recognized,
    # while keeping the migration fail-closed for truly unknown tables.
    known_tables = set(Base.metadata.tables) | {MIGRATION_TABLE}
    unknown = tables - known_tables
    if unknown:
        raise PilotSchemaMigrationError(f"unknown public tables present; refusing migration: {sorted(unknown)!r}")

    for table, required in _LEGACY_REQUIRED.items():
        if table in tables:
            missing = required - _columns(connection, table)
            if missing:
                raise PilotSchemaMigrationError(
                    f"{table} is not a recognized pre-pilot shape; missing columns: {sorted(missing)!r}"
                )


def _add_column_if_missing(connection: Any, table: str, column: str, sql_type: str) -> None:
    if column not in _columns(connection, table):
        connection.execute(text(f"ALTER TABLE {table} ADD COLUMN {column} {sql_type}"))


def _verify_current_shape(connection: Any) -> None:
    """Ensure every ORM-declared table and column exists before versioning it."""
    inspector = inspect(connection)
    tables = set(inspector.get_table_names(schema="public"))
    missing_tables = set(Base.metadata.tables) - tables
    if missing_tables:
        raise PilotSchemaMigrationError(f"current schema is missing ORM tables: {sorted(missing_tables)!r}")
    missing_columns: dict[str, list[str]] = {}
    for table_name, table in Base.metadata.tables.items():
        actual = {str(column["name"]) for column in inspector.get_columns(table_name, schema="public")}
        missing = sorted(column.name for column in table.columns if column.name not in actual)
        if missing:
            missing_columns[table_name] = missing
    if missing_columns:
        raise PilotSchemaMigrationError(f"current schema is missing ORM columns: {missing_columns!r}")


def _apply_v1(connection: Any) -> None:
    # create_all only creates absent tables; explicit additions below handle
    # columns introduced after a pre-pilot table was first created.
    Base.metadata.create_all(bind=connection)
    _add_column_if_missing(connection, "session_history", "meta", "JSONB")
    for column, sql_type in (
        ("exhausted_until", "TIMESTAMP WITHOUT TIME ZONE"),
        ("retry_after", "TIMESTAMP WITHOUT TIME ZONE"),
        ("last_used_at", "TIMESTAMP WITHOUT TIME ZONE"),
        ("state_meta", "JSONB"),
    ):
        _add_column_if_missing(connection, "provider_key_states", column, sql_type)
    for column in ("key_name_fingerprint", "key_value_fingerprint"):
        _add_column_if_missing(connection, "provider_state_overrides", column, "VARCHAR(64)")
    _verify_current_shape(connection)


def _apply_v2(connection: Any) -> None:
    """Add durable member profiles and owner-scoped compact itineraries."""
    Base.metadata.create_all(bind=connection)
    _verify_current_shape(connection)


def _apply_v3(connection: Any) -> None:
    """Add first-party accounts, opaque sessions, and one-use mail tokens."""
    Base.metadata.create_all(bind=connection)
    _verify_current_shape(connection)


def migrate_pilot_schema(engine: Engine | None = None) -> int:
    """Apply known pilot migrations and return the resulting schema version.

    No startup code calls this function.  It commits only after all checks and
    DDL succeed; any error rolls back both the version marker and schema DDL.
    """
    engine = engine or get_engine()
    if engine.dialect.name != "postgresql":
        raise PilotSchemaMigrationError(
            f"pilot schema migration requires PostgreSQL, got {engine.dialect.name!r}"
        )
    with engine.begin() as connection:
        if connection.dialect.name == "postgresql":
            connection.execute(text("SET LOCAL lock_timeout = '5s'"))
            connection.execute(text("SET LOCAL statement_timeout = '60s'"))
        _ensure_version_table(connection)
        version = _read_version(connection)
        tables = _public_tables(connection) - {MIGRATION_TABLE}
        _validate_known_state(connection, tables)
        if version == CURRENT_VERSION:
            _verify_current_shape(connection)
            return version
        if version not in {0, 1, 2}:
            raise PilotSchemaMigrationError(f"no migration path from version {version}")
        if version == 0:
            _apply_v1(connection)
            version = 1
        if version == 1:
            _apply_v2(connection)
            version = 2
        if version == 2:
            _apply_v3(connection)
        connection.execute(
            text(
                f"INSERT INTO {MIGRATION_TABLE} (version, applied_at) "
                "VALUES (:version, CURRENT_TIMESTAMP)"
            ),
            {"version": CURRENT_VERSION},
        )
        return CURRENT_VERSION


def main() -> int:
    parser = argparse.ArgumentParser(description="Apply the reviewed pilot PostgreSQL schema migration")
    parser.add_argument("--confirm-pilot-migration", action="store_true", help="explicitly authorize this operator-run migration")
    args = parser.parse_args()
    if not args.confirm_pilot_migration:
        parser.error("refusing to run without --confirm-pilot-migration")
    print(f"pilot schema version {migrate_pilot_schema()}")
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised by operators
    raise SystemExit(main())
