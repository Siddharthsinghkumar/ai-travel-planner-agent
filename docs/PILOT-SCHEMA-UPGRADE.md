# Pilot schema-upgrade proof

Status: local proof only; this is not a production migration.

The first-user roadmap requires a versioned database schema path before pilot
data is stored. The current `agents.database.init_db()` calls SQLAlchemy
`Base.metadata.create_all()` and then has narrow compatibility helpers for a
few `provider_key_states` and `provider_state_overrides` columns. `create_all`
creates missing tables, but it does not alter an existing table when a model
gains a column, constraint, index, or type change.

## What the proof covers

`tests_slow/test_pilot_schema_upgrade.py` creates synthetic pre-pilot
`session_history` and `provider_key_states` tables, inserts representative
legacy rows, runs the current initializer, and verifies that:

- all current pilot tables are present;
- the legacy rows remain intact;
- the four provider-key columns handled by the existing compatibility helper
  are added; and
- `session_history.meta`, which is declared by the current model but absent in
  the old table, remains absent. This is the explicit migration gap: the test
  proves that `create_all` is not a general schema-upgrade mechanism.

The test is opt-in. Without `POSTGRES_SCHEMA_UPGRADE_DATABASE_URL` it skips.
It refuses SQLite, remote hosts, and database names that do not contain
`schema_upgrade`, `migration_test`, or `disposable`. Cleanup drops only the
synthetic tables in that explicitly disposable local database. No provider,
LLM, or network API is contacted.

## Reproduction command

Start a disposable local PostgreSQL database, then run:

```bash
POSTGRES_SCHEMA_UPGRADE_DATABASE_URL=postgresql+psycopg2://user:password@127.0.0.1:55433/schema_upgrade_test \
  venv/bin/python -m pytest tests_slow/test_pilot_schema_upgrade.py -q
```

Expected result with the database available:

```text
2 passed
```

The default command without the explicit URL is intentionally non-destructive
and reports two skipped tests:

```bash
venv/bin/python -m pytest tests_slow/test_pilot_schema_upgrade.py -q
# 2 skipped (no POSTGRES_SCHEMA_UPGRADE_DATABASE_URL)
```

## What a real migration still needs

Before the pilot database is treated as upgradeable, add a migration framework
(the roadmap names Alembic) and commit an initial baseline revision matching
the deployed PostgreSQL schema. Every subsequent schema change needs a
reviewed, ordered revision that is exercised against a copy of the prior
schema containing representative data. The release procedure also needs:

1. a schema version table and startup/deploy-time migration command;
2. forward migrations for columns, indexes, constraints, and type changes,
   including backfill and nullability sequencing where needed;
3. lock/timeout and transaction behavior appropriate for the table size;
4. an expand/contract plan for changes that must support old and new app
   versions during rollout; and
5. a tested backup/restore and rollback policy. A down revision alone is not
   a safe rollback for destructive data changes.

Until those pieces exist, take the documented pre-deploy backup and treat any
schema-affecting release as an operator-reviewed compatibility event. This
proof demonstrates preservation for the current shape; it does not authorize
running `create_all` against an arbitrary production database.
