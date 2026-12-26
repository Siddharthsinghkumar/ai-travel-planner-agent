# PostgreSQL Persistence, Migration and Backups Contract

Status: active canonical contract — reviewed 2026-12-11 against the Compose deployment
Scope: single-node Docker Compose + PostgreSQL deployment

> The active production topology uses PostgreSQL. Follow the PostgreSQL
> procedure below. The SQLite material later in this document is historical
> only and must not be used for the Compose pilot.

## Production Persistence Choice

- Supported production DB for this deployment contract: **PostgreSQL 16**.
- Canonical live DB location: the `postgres_data` Compose volume, addressed by
  `postgres:5432` from the API service.
- PostgreSQL publishes no host port: `deploy/compose.prod.yml` keeps
  `ports: !reset []` and only `expose`s 5432, so a host `psql`/`pg_dump`
  cannot reach it — and is not required.
- The API has no host DB file; it connects with the injected `DATABASE_URL`.
- Expected ownership:
  - The operator owns the Docker volume, the host backup directory and the
    off-host copy destination.
  - The operator owns restore drills and incident rollback decisions.
- Durability assumption:
  - Live DB is stored on persistent node storage.
  - An off-host backup copy is required for host-loss recovery.

The API and PostgreSQL communicate only over the private Compose network. Do
not use a SQLite URL or a host `localhost` database URL in production.

## Operator environment

Every command below runs from the repository checkout on the deployment host,
with one protected Compose interpolation file kept outside the checkout
(mode 600), for example `/home/llm-agent/compose.env`. That file holds
`API_IMAGE`, `API_ENV_FILE`, `DATABASE_URL`, `POSTGRES_USER`, `POSTGRES_DB`,
`POSTGRES_PASSWORD_FILE`, `FRONTEND_DIST_DIR`, `BACKUP_DIR`, `TRAVEL_DOMAIN`,
`TLS_ACME_EMAIL` and the Grafana secret paths.

```bash
cd ~/app                                   # repository checkout
export COMPOSE_ENV_FILE=/home/llm-agent/compose.env
export BACKUP_DIR=/srv/levasion/backups

# Shorthand for the canonical Compose command, used by every step below.
compose() {
  docker compose --env-file "$COMPOSE_ENV_FILE" \
    -f docker-compose.yml -f deploy/compose.prod.yml "$@"
}
```

Canonical stack command (identical to `compose up -d`):

```bash
docker compose --env-file "$COMPOSE_ENV_FILE" -f docker-compose.yml -f deploy/compose.prod.yml up -d
```

Both backup wrappers take the same Compose inputs:

| Variable | Default | Purpose |
|---|---|---|
| `COMPOSE_ENV_FILE` | `.env.compose.prod` | Compose interpolation env file. Required; the wrapper exits 2 if it is missing. |
| `COMPOSE_FILE` | `docker-compose.yml:deploy/compose.prod.yml` | Colon-separated Compose file list, in `docker compose -f` order. Set it for drills. |
| `COMPOSE_PROJECT_NAME` | unset | Optional explicit project name. Set it for drills so the wrapper cannot target the live project. |
| `POSTGRES_SERVICE` | `postgres` | Compose service that runs PostgreSQL. |
| `BACKUP_DIR` | `/var/backups/llm-travel-agent` | Host directory for `.dump`, `.sha256`, `.manifest`. |
| `RETAIN_COUNT` | `14` | Keep the newest N dumps; older `.dump`/`.sha256`/`.manifest` triples are pruned. |

The database user and database name are read from `POSTGRES_USER` /
`POSTGRES_DB` **inside** the `postgres` service, so the host environment cannot
accidentally point a backup at the wrong database. An empty or placeholder
value aborts with exit 2 before anything is dumped. A non-running `postgres`
service aborts with exit 2 before any file is created.

## Canonical backup method

Canonical method: PostgreSQL custom-format dump with a checksum and a
backup-bound manifest, produced by `deploy/backup/compose_pg_backup.sh`.
The wrapper runs every PostgreSQL client command inside the private Compose
`postgres` service; the host needs no `pg_dump` binary, no client tools and no
database port.

Why this method:

- Produces a portable PostgreSQL archive (`pg_dump -Fc --no-owner --no-acl`).
- The manifest counts are generated from an **isolated restore of that archive**
  into a temporary database, not from a later mutable live database, so the
  counts stay bound to the dump.
- The wrapper validates the archive with `pg_restore --list`, writes the dump,
  checksum and manifest as a set, and publishes the manifest last: a dump
  without a manifest is never left behind, and a failed run removes its
  partial files and its temporary database.

Do not use as default:

- Plain copies of the `postgres_data` volume.
- Any dump without its matching `.sha256` and `.manifest` artifacts.

## Taking a backup

```bash
export COMPOSE_ENV_FILE=/home/llm-agent/compose.env
export BACKUP_DIR=/srv/levasion/backups

deploy/backup/compose_pg_backup.sh
```

Output (last lines) on success:

```text
backup_path=/srv/levasion/backups/pg_backup_20261211T054918Z.dump
checksum_path=/srv/levasion/backups/pg_backup_20261211T054918Z.dump.sha256
manifest_path=/srv/levasion/backups/pg_backup_20261211T054918Z.dump.manifest
database=llm_travel
tables_recorded=12
retain_count=14
```

Artifacts in `BACKUP_DIR`:

- `pg_backup_<UTC>.dump` — custom-format archive.
- `pg_backup_<UTC>.dump.sha256` — `<sha256>  <basename>`; verify with
  `cd "$BACKUP_DIR" && sha256sum -c pg_backup_<UTC>.dump.sha256` (prints `OK`).
- `pg_backup_<UTC>.dump.manifest` — `backup_sha256=`, `database=`, then one
  `<table>\t<rows>` line per public table, all captured from the isolated
  restore of that same archive.

A backup is usable only when all three files are present and the checksum
verifies. Copy all three off-host together: the restore drill refuses a dump
whose `.manifest` is missing or whose SHA-256 does not match.

## Backup schedule and retention

- Daily full backup at `02:30` server local time.
- Mandatory pre-deploy backup before any release that can change schema or data.
- On-node retention: keep the last **14** dumps (`RETAIN_COUNT=14`).
- Off-host retention: keep the last **30** daily copies (operator policy/tools).
- Required off-host copy: platform-owner-managed durable store (object storage
  or equivalent).

Operator timer (`/etc/cron.d/llm-travel-agent-backup`, mode 644, root-owned):

```text
30 2 * * * llm-agent cd /home/llm-agent/app && COMPOSE_ENV_FILE=/home/llm-agent/compose.env BACKUP_DIR=/srv/levasion/backups /home/llm-agent/app/deploy/backup/compose_pg_backup.sh >> /var/log/llm-travel-agent-backup.log 2>&1
```

A daily `systemd` timer that runs the same command is equivalent. Both are
operator configuration; neither is repository state.

## Schema change path (what actually runs)

Two mechanisms exist. Neither is a general migration framework.

1. **Automatic, on API container start.**
   `api/app.py` calls `agents.database.init_db()` during startup. `init_db()`
   runs `Base.metadata.create_all()` plus two narrow compatibility helpers
   (`_ensure_provider_key_state_columns`, `_ensure_provider_override_columns`)
   that `ADD COLUMN` a fixed list of columns when they are missing.
   - Effect: missing **tables** are created; those listed **columns** are added.
   - Idempotent: an existing table is left alone; restarting the container is
     safe and repeats the same checks.
   - Not covered: column type changes, new constraints, indexes, drops,
     backfills, nullability sequencing, or any data rewrite. `create_all` does
     not alter an existing table.
   - Consequence: a release that changes an existing table beyond that fixed
     column list is **not** applied automatically.

2. **Operator-run, explicit pilot migration.**
   `core/pilot_schema_migrations.py` is deliberately **not imported by
   startup**. Run it yourself when the release notes call for a pilot schema
   version bump:

   ```bash
   export COMPOSE_ENV_FILE=/home/llm-agent/compose.env

   # 1. Back up first (see “Pre-deploy backup rule”).
   deploy/backup/compose_pg_backup.sh

   # 2. Apply the versioned pilot migration inside the API container.
   docker compose --env-file "$COMPOSE_ENV_FILE" \
     -f docker-compose.yml -f deploy/compose.prod.yml \
     exec -T api python -m core.pilot_schema_migrations --confirm-pilot-migration
   # prints: pilot schema version 2
   ```

   Behaviour (verified 2026-12-11 against a disposable PostgreSQL 16 database):

   - Versioned: writes one row to `pilot_schema_migrations`; more than one
     version row makes it refuse.
   - Transactional: DDL and the version marker commit together; any error rolls
     back both.
   - Idempotent: at `CURRENT_VERSION` it re-verifies that every ORM table and
     column exists and returns the same version without touching data. Running
     it twice is a no-op (verified: `2` then `2`, one version row). Existing
     version-1 pilot databases are upgraded with the member profile and
     compact itinerary tables while preserving existing rows.
   - Fail-closed: it refuses unknown public tables (for example an unrelated
     `drill_rows` table), a legacy `session_history`/`provider_key_states` that
     is missing its expected columns, an unsupported version, or a
     non-PostgreSQL `DATABASE_URL` (verified: the unknown table was refused).
   - Bounded locks: `SET LOCAL lock_timeout = '5s'` and
     `SET LOCAL statement_timeout = '60s'` per transaction, so a blocked
     migration fails fast instead of stalling the API.
   - Requires the explicit `--confirm-pilot-migration` flag; without it the
     command exits 2 and changes nothing.

   The module ships in the API image (`COPY . /app`), so `exec` works without
   installing anything on the host. It runs as the API container user, so the
   image must be the release being deployed.

Reference: `docs/PILOT-SCHEMA-UPGRADE.md` records why `create_all` is not an
upgrade mechanism, and what a reviewed migration framework (Alembic baseline,
ordered revisions, expand/contract) still requires.

### Pre-deploy backup rule

Any release that can touch schema or data follows this order. A backup taken
before the deploy is the only supported rollback for a schema change.

```bash
export COMPOSE_ENV_FILE=/home/llm-agent/compose.env
export BACKUP_DIR=/srv/levasion/backups

# 1. Back up and verify BEFORE changing anything.
deploy/backup/compose_pg_backup.sh
DUMP=$(ls -1t "$BACKUP_DIR"/pg_backup_*.dump | head -1)
(cd "$BACKUP_DIR" && sha256sum -c "$(basename "$DUMP").sha256")

# 2. Copy the dump, checksum and manifest off-host (see “Off-host copy”).

# 3. Deploy the tested image. The Compose env file supplies API_IMAGE.
compose up -d

# 4. Apply the operator-run pilot migration only if the release notes require it.
compose exec -T api python -m core.pilot_schema_migrations --confirm-pilot-migration

# 5. Verify.
compose ps
curl -fsS https://<owner-domain>/health/live
curl -fsS https://<owner-domain>/health
BASE_URL=https://<owner-domain> scripts/deploy_smoke.sh
```

Keep the dump path, its SHA-256 and the deploy time in the release record.

## Off-host copy

The node is a single point of failure; an on-node dump is not a backup.

```bash
export BACKUP_DIR=/srv/levasion/backups
DUMP=$(ls -1t "$BACKUP_DIR"/pg_backup_*.dump | head -1)

# Option A — object storage (example: AWS CLI profile owned by the operator)
aws s3 cp "$DUMP"          "s3://<owner-bucket>/llm-travel-agent/$(basename "$DUMP")"
aws s3 cp "$DUMP.sha256"   "s3://<owner-bucket>/llm-travel-agent/$(basename "$DUMP").sha256"
aws s3 cp "$DUMP.manifest" "s3://<owner-bucket>/llm-travel-agent/$(basename "$DUMP").manifest"

# Option B — rsync to an owner-managed host
rsync -av --partial "$DUMP" "$DUMP.sha256" "$DUMP.manifest" \
  backup@<backup-host>:/srv/backups/llm-travel-agent/

# Verify on the destination (not on the source node)
cd /srv/backups/llm-travel-agent && sha256sum -c "$(basename "$DUMP").sha256"
```

A restore path that has only ever been copied, never restored, is unverified.
Run the drill below at least monthly and before the first pilot invitation, and
record the result.

## Restore drill (scratch database, read-only toward live data)

The drill restores the dump into a **scratch** database inside the same
`postgres` service, compares tables and row counts against the backup-bound
manifest, optionally checks a known marker, and drops only the scratch
database it created. The live database is never the restore target: the
wrapper refuses a `SCRATCH_DB` equal to `POSTGRES_DB`.

1. Seed a marker, take a fresh backup that contains it, and note the value:

   ```bash
   export COMPOSE_ENV_FILE=/home/llm-agent/compose.env
   export BACKUP_DIR=/srv/levasion/backups

   TS=$(date -u +%Y%m%dT%H%M%SZ)
   printf "CREATE TABLE IF NOT EXISTS restore_drill_marker (id serial primary key, value text not null);\nTRUNCATE restore_drill_marker;\nINSERT INTO restore_drill_marker (value) VALUES ('drill-%s');\n" "$TS" > /tmp/seed_marker.sql
   compose exec -T postgres sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -v ON_ERROR_STOP=1' < /tmp/seed_marker.sql

   deploy/backup/compose_pg_backup.sh
   ```

   The marker value is `drill-<UTC timestamp>`, for example
   `drill-20261211T055731Z`. The marker table is truncated first so it holds
   exactly one row; the drill compares the first row, and a table with several
   rows would compare against an arbitrary one.

2. Run the drill against that dump:

   ```bash
   DUMP=$(ls -1t /srv/levasion/backups/pg_backup_*.dump | head -1)

   export COMPOSE_ENV_FILE=/home/llm-agent/compose.env
   export SCRATCH_DB=llm_travel_restore_test
   export EXPECTED_MARKER_TABLE=restore_drill_marker
   export EXPECTED_MARKER_COLUMN=value
   export EXPECTED_MARKER_VALUE='drill-20261211T055731Z'   # the value printed above

   deploy/backup/compose_pg_restore_test.sh "$DUMP"
   ```

   Expected output:

   ```text
   === Restore drill: /srv/levasion/backups/pg_backup_<UTC>.dump -> scratch DB llm_travel_restore_test ===
   marker_check=PASS table=restore_drill_marker column=value value=drill-<UTC>

   === Row counts (scratch vs backup-bound snapshot) ===
   restore_drill_marker                     scratch=1        snapshot=1
   ...
   === Restore test PASSED ===
   ```

3. Exercise negative cases at least once. Each must exit non-zero:

   | Case | Expected |
   |---|---|
   | `EXPECTED_MARKER_VALUE='wrong-value'` | exit 1, `ERROR: marker mismatch` |
   | Tampered dump (append one byte) | exit 1, `ERROR: backup-bound manifest checksum mismatch` |
   | Missing `<dump>.manifest` | exit 2, `ERROR: backup-bound manifest not found` |
   | `SCRATCH_DB` equal to `POSTGRES_DB` | exit 2, `ERROR: SCRATCH_DB must not be the live database` |
   | `EXPECTED_MARKER_TABLE` set without a value | exit 2 |
   | Pre-existing scratch database | exit 3, refuses to drop it |

   ```bash
   # Tampered-dump case, without touching the good dump:
   cp "$DUMP" /tmp/tampered.dump
   cp "$DUMP.manifest" /tmp/tampered.dump.manifest
   printf 'X' >> /tmp/tampered.dump
   deploy/backup/compose_pg_restore_test.sh /tmp/tampered.dump   # exit 1
   rm -f /tmp/tampered.dump /tmp/tampered.dump.manifest
   ```

4. Reset an existing scratch database explicitly, or keep the restored copy
   for inspection:

   ```bash
   # The only path that drops a pre-existing scratch database:
   DROP_EXISTING_SCRATCH_DB=1 deploy/backup/compose_pg_restore_test.sh "$DUMP"

   # Keep the restored database for manual inspection:
   KEEP_SCRATCH_DB=1 deploy/backup/compose_pg_restore_test.sh "$DUMP"
   compose exec -T postgres sh -c 'psql -U "$POSTGRES_USER" -d llm_travel_restore_test -c "\dt"'
   compose exec -T postgres sh -c 'dropdb -U "$POSTGRES_USER" --if-exists llm_travel_restore_test'
   ```

Exit codes: `0` pass, `1` failed verification, `2` usage/config/unsafe input,
`3` scratch database already exists and was not explicitly reset.

## Full restore during an incident (live database)

Only when the release record says the live database must be replaced. This is
destructive: take a fresh dump of the current (possibly broken) state first so
the attempt itself is reversible.

```bash
export COMPOSE_ENV_FILE=/home/llm-agent/compose.env
export BACKUP_DIR=/srv/levasion/backups

START=$(date -u +%s)          # recovery-time measurement begins

# 1. Stop writers.
compose stop api

# 2. Preserve the current state.
deploy/backup/compose_pg_backup.sh

# 3. Restore into a staging database, then swap it in.
DUMP=/srv/levasion/backups/pg_backup_<UTC>.dump
compose exec -T postgres sh -c 'dropdb -U "$POSTGRES_USER" --if-exists restoration_db && createdb -U "$POSTGRES_USER" restoration_db'
compose exec -T postgres sh -c 'pg_restore --no-owner --no-acl -U "$POSTGRES_USER" -d restoration_db' < "$DUMP"
compose exec -T postgres sh -c 'dropdb -U "$POSTGRES_USER" --if-exists "$POSTGRES_DB" && createdb -U "$POSTGRES_USER" -T restoration_db "$POSTGRES_DB"'

# 4. Confirm the restored counts against the dump manifest before starting traffic.
deploy/backup/compose_pg_restore_test.sh "$DUMP"    # scratch comparison, exit 0

# 5. Start the API on the image that matches the dump and verify.
compose up -d api
curl -fsS https://<owner-domain>/health/live
curl -fsS https://<owner-domain>/health

# 6. Record elapsed recovery time.
END=$(date -u +%s)
echo "recovery_elapsed_seconds=$((END-START))" | tee -a "${BACKUP_DIR:-/var/backups/llm-travel-agent}/recovery.log"
```

## Rollback

### Code-only rollback (no schema change)

```bash
export COMPOSE_ENV_FILE=/home/llm-agent/compose.env
START=$(date -u +%s)

# Prior tested digest, recorded with the previous release.
export API_IMAGE=registry.example.com/llm-travel-agent@sha256:<prior-digest>

compose up -d api

# Confirm the running container uses the prior image.
compose images api
compose ps api

# Health, then a request through the public ingress.
curl -fsS https://<owner-domain>/health/live
curl -fsS https://<owner-domain>/health
curl -fsS -o /dev/null -w '%{http_code}\n' https://<owner-domain>/planner

END=$(date -u +%s)
echo "rollback_elapsed_seconds=$((END-START))" | tee -a "${BACKUP_DIR:-/var/backups/llm-travel-agent}/recovery.log"
```

`API_IMAGE` in the shell overrides the value in the Compose env file, so this
is a one-command image swap. `up -d api` recreates only the API container;
Caddy re-resolves the `api` service name over the Compose network. Restart
Caddy (`compose up -d api caddy`) only when the ingress configuration itself
changed.

The database is untouched, so no restore is needed when the prior and candidate
images agree on schema.

### Schema-breaking rollback

Prefer restoring the pre-deploy backup and the matching prior `API_IMAGE`
together, because the database and the application must agree on schema:

1. Stop the API: `compose stop api`.
2. Restore the pre-deploy dump with the full-restore procedure, using the prior
   `API_IMAGE`.
3. Start the prior image, then verify `/health/live`, `/health` and
   `BASE_URL=https://<owner-domain> scripts/deploy_smoke.sh`.
4. Record `rollback_elapsed_seconds` and the dump path in the incident log.

The pilot migration has no down revision: a destructive forward step is only
reversed by a restore. Avoid ad-hoc schema edits during an incident.

### Recording elapsed recovery time

Record every drill and incident as one machine-readable line so the next review
can compare them:

```text
2026-12-11T06:00:00Z event=rollback image_sha256=<prior-digest> backup=pg_backup_<UTC>.dump rollback_elapsed_seconds=NN health=200
```

Start timing at the first disruptive command (`stop`/`up -d api`) and stop
after the public health check returns 200 — not when the last shell command
exits.

## Legacy host scripts (do not use for the Compose pilot)

`deploy/backup/pg_backup.sh` and `deploy/backup/pg_restore_test.sh` are the
**legacy, non-Compose** path. They require host PostgreSQL client tools and
`PGHOST`/`PGPORT`/`PGUSER`/`PGPASSWORD`/`PGDATABASE` reaching a published
database port. The production overlay publishes no database port, so they
cannot run against the Compose deployment. They are retained for an older
host-installed PostgreSQL instance and as fixture-tested reference material
(`tests/test_pg_restore_test.py`); use the Compose wrappers above.

## Legacy SQLite restore procedure (archived; not for the Compose pilot)

The following numbered steps apply only to an older systemd/SQLite
installation. Do not use them for `deploy/compose.prod.yml`.

### A) Bad deploy rollback (same host)

1. Stop app process (`systemctl stop llm-travel-agent`).
2. Confirm process is down.
3. Select restore point from `/var/backups/llm-travel-agent/`.
4. Copy backup file to canonical DB path:
   - target: `/var/lib/llm-travel-agent/local.db`
5. Restore ownership/permissions for app service account.
6. Start app process (`systemctl start llm-travel-agent`).
7. Run deployment smoke (`scripts/deploy_smoke.sh`) and verify `/health/ready`, `/health`, `/health/deep`, `/ask`.

### B) Host loss / replacement

1. Provision replacement host with canonical topology from `docs/deployment-topology.md`.
2. Restore environment/secrets per `docs/environment-secrets-contract.md`.
3. Retrieve latest valid off-host DB backup.
4. Place DB at `/var/lib/llm-travel-agent/local.db` with correct ownership.
5. Start Caddy + app service.
6. Run smoke and operator checks.

## Legacy SQLite operator commands (archived reference)

```bash
# Backup using canonical script and defaults
DATABASE_URL='sqlite:////var/lib/llm-travel-agent/local.db' \
BACKUP_DIR='/var/backups/llm-travel-agent' \
RETAIN_COUNT=14 \
scripts/sqlite_backup.sh

# List backups
ls -1t /var/backups/llm-travel-agent/backup_*.db
```

## Verification log

### 2026-12-11 — Compose wrappers against a disposable PostgreSQL 16 fixture

Isolated Compose project `levasion-agent4`, synthetic tables only, no live
data, no provider calls.

| Check | Result |
|---|---|
| `bash -n deploy/backup/*.sh` | exit 0 for all four scripts |
| `compose_pg_backup.sh` | exit 0; emitted `.dump` (4967 B), `.sha256`, `.manifest`; `tables_recorded=2`; manifest `drill_rows=5`, `restore_drill_marker=1`; `sha256sum -c` → `OK` |
| `compose_pg_restore_test.sh` with marker | exit 0; `marker_check=PASS`; `drill_rows scratch=5 snapshot=5`; `restore_drill_marker scratch=1 snapshot=1`; `=== Restore test PASSED ===` |
| Bad marker value | exit 1, `ERROR: marker mismatch` |
| Tampered dump | exit 1, checksum mismatch |
| Manifest row count forged to 9999 | exit 1, `ERROR: row count mismatch for drill_rows (scratch=5 snapshot=9999)` |
| Pre-existing scratch database | exit 3, refused; sentinel row preserved (`SELECT v FROM sentinel_keep_me` → `42`) |
| `SCRATCH_DB` = live `POSTGRES_DB` | exit 2, refused |
| `DROP_EXISTING_SCRATCH_DB=1` | exit 0, resets only when explicitly requested |
| `KEEP_SCRATCH_DB=1` | exit 0, scratch database retained |
| Cleanup | no `llm_backup_manifest_*` database and no `*.partial` file left behind |
| `migrate_pilot_schema` first run | version `2` |
| `migrate_pilot_schema` second run | version `2` (idempotent, one version row) |
| Unknown public table present | refused: `unknown public tables present; refusing migration` |
| `venv/bin/python -m pytest -q tests/test_pg_restore_test.py` | 10 passed |

Defect found and fixed during this review: `docker compose exec -T` attaches
stdin, so a `psql` call inside a `while read` loop consumed the loop's own
input and silently recorded only the first table in the manifest. Both wrappers
now close stdin for every call that takes no piped input.

## Reference Basis

- SQLite backup API / online backup guidance: https://www.sqlite.org/backup.html
- SQLite `VACUUM INTO`: https://www.sqlite.org/lang_vacuum.html
- FastAPI deployment concepts (startup/restart/ops context): https://fastapi.tiangolo.com/deployment/concepts/
- `pg_dump` / `pg_restore` custom format: https://www.postgresql.org/docs/16/app-pgdump.html, https://www.postgresql.org/docs/16/app-pgrestore.html
