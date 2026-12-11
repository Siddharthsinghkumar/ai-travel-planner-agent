#!/usr/bin/env bash
set -euo pipefail

# Compose-native restore drill — canonical restore verification for the pilot.
#
# PostgreSQL client commands run inside the private `postgres` service, so the
# host needs no `psql`/`pg_restore` binaries. The dump, checksum and manifest
# stay on the host.
#
# Usage (from the repository checkout, stack already healthy):
#   COMPOSE_ENV_FILE=/home/llm-agent/compose.env \
#     deploy/backup/compose_pg_restore_test.sh <backup_file.dump>
#
# Env:
#   COMPOSE_ENV_FILE           Compose interpolation env file (default: .env.compose.prod)
#   COMPOSE_FILE               Colon-separated compose files
#                              (default: docker-compose.yml:deploy/compose.prod.yml)
#   COMPOSE_PROJECT_NAME       Optional isolated project name (drills use this)
#   POSTGRES_SERVICE           Compose service running PostgreSQL (default: postgres)
#   SNAPSHOT_MANIFEST          Backup-bound manifest (default: <backup_file>.manifest)
#   SCRATCH_DB                 Scratch database name (default: llm_travel_restore_test)
#   EXPECTED_MARKER_TABLE      Optional table holding a known marker row
#   EXPECTED_MARKER_COLUMN     Marker column (default: value)
#   EXPECTED_MARKER_VALUE      Required when EXPECTED_MARKER_TABLE is set
#   DROP_EXISTING_SCRATCH_DB   default 0; set 1 only for an explicit reset
#   KEEP_SCRATCH_DB            default 0; set 1 to retain the scratch database
#
# Exit codes: 0 pass, 1 failed verification, 2 usage/config/unsafe input,
# 3 scratch database already exists and was not explicitly reset.

BACKUP_FILE="${1:-}"
COMPOSE_ENV_FILE="${COMPOSE_ENV_FILE:-.env.compose.prod}"
COMPOSE_FILE="${COMPOSE_FILE:-docker-compose.yml:deploy/compose.prod.yml}"
COMPOSE_PROJECT_NAME="${COMPOSE_PROJECT_NAME:-}"
POSTGRES_SERVICE="${POSTGRES_SERVICE:-postgres}"
SNAPSHOT_MANIFEST="${SNAPSHOT_MANIFEST:-$BACKUP_FILE.manifest}"
SCRATCH_DB="${SCRATCH_DB:-llm_travel_restore_test}"
EXPECTED_MARKER_TABLE="${EXPECTED_MARKER_TABLE:-}"
EXPECTED_MARKER_COLUMN="${EXPECTED_MARKER_COLUMN:-value}"
EXPECTED_MARKER_VALUE="${EXPECTED_MARKER_VALUE:-}"
DROP_EXISTING_SCRATCH_DB="${DROP_EXISTING_SCRATCH_DB:-0}"
KEEP_SCRATCH_DB="${KEEP_SCRATCH_DB:-0}"

if [[ -z "$BACKUP_FILE" || ! -f "$BACKUP_FILE" ]]; then
  echo "Usage: $0 <backup_file.dump>" >&2
  echo "ERROR: backup file not found: ${BACKUP_FILE:-<none>}" >&2
  exit 2
fi
if [[ ! -f "$SNAPSHOT_MANIFEST" ]]; then
  echo "ERROR: backup-bound manifest not found: $SNAPSHOT_MANIFEST" >&2
  echo "HINT: use the .manifest emitted by compose_pg_backup.sh next to the .dump" >&2
  exit 2
fi
if [[ -n "$EXPECTED_MARKER_TABLE" && -z "$EXPECTED_MARKER_VALUE" ]]; then
  echo "ERROR: EXPECTED_MARKER_VALUE is required when EXPECTED_MARKER_TABLE is set" >&2
  exit 2
fi
for identifier in "$SCRATCH_DB" "$EXPECTED_MARKER_TABLE" "$EXPECTED_MARKER_COLUMN"; do
  if [[ -n "$identifier" && ! "$identifier" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]]; then
    echo "ERROR: unsafe SQL identifier: $identifier" >&2
    exit 2
  fi
done
if [[ ! -f "$COMPOSE_ENV_FILE" ]]; then
  echo "ERROR: compose env file not found: $COMPOSE_ENV_FILE (set COMPOSE_ENV_FILE)" >&2
  exit 2
fi

# Bind the dump to its manifest before touching the database.
expected_sha="$(sed -n 's/^backup_sha256=//p' "$SNAPSHOT_MANIFEST")"
actual_sha="$(sha256sum "$BACKUP_FILE" | awk '{print $1}')"
if [[ -z "$expected_sha" || "$expected_sha" != "$actual_sha" ]]; then
  echo "ERROR: backup-bound manifest checksum mismatch" >&2
  echo "  manifest=$SNAPSHOT_MANIFEST expected=${expected_sha:-<missing>} actual=$actual_sha" >&2
  exit 1
fi

COMPOSE=(docker compose --env-file "$COMPOSE_ENV_FILE")
if [[ -n "$COMPOSE_PROJECT_NAME" ]]; then
  COMPOSE+=(--project-name "$COMPOSE_PROJECT_NAME")
fi
IFS=':' read -r -a compose_files <<< "$COMPOSE_FILE"
for compose_file in "${compose_files[@]}"; do
  [[ -n "$compose_file" ]] || continue
  COMPOSE+=(-f "$compose_file")
done

if [[ -z "$("${COMPOSE[@]}" ps -q "$POSTGRES_SERVICE")" ]]; then
  echo "ERROR: compose service '$POSTGRES_SERVICE' is not running" >&2
  exit 2
fi

# `docker compose exec -T` still attaches stdin. Every call that takes no
# piped input closes stdin so a psql call inside a `while read` loop cannot
# consume the loop's own input.
compose_exec() {
  "${COMPOSE[@]}" exec -T "$POSTGRES_SERVICE" "$@" < /dev/null
}
compose_psql() {
  local database="$1" sql="$2"
  compose_exec sh -c 'psql -U "$POSTGRES_USER" -d "$1" -tAc "$2"' sh "$database" "$sql"
}

live_db="$(compose_exec sh -c 'printf "%s" "${POSTGRES_DB:-}"')"
if [[ -n "$live_db" && "$SCRATCH_DB" == "$live_db" ]]; then
  echo "ERROR: SCRATCH_DB must not be the live database: $live_db" >&2
  exit 2
fi

# Never destroy a fixed-name scratch database unless explicitly requested.
if ! existing="$(compose_psql postgres "SELECT 1 FROM pg_database WHERE datname='$SCRATCH_DB'")"; then
  echo "ERROR: could not query pg_database in the $POSTGRES_SERVICE service" >&2
  exit 2
fi
if [[ "$existing" == "1" ]]; then
  if [[ "$DROP_EXISTING_SCRATCH_DB" != "1" ]]; then
    echo "ERROR: scratch database already exists: $SCRATCH_DB (refusing to drop it)" >&2
    echo "HINT: set DROP_EXISTING_SCRATCH_DB=1 to reset it explicitly" >&2
    exit 3
  fi
  echo "reset_scratch_db=$SCRATCH_DB (DROP_EXISTING_SCRATCH_DB=1)"
  compose_exec sh -c 'dropdb -U "$POSTGRES_USER" "$1"' sh "$SCRATCH_DB"
fi

created=0
cleanup() {
  if (( created == 1 )) && [[ "$KEEP_SCRATCH_DB" != "1" ]]; then
    compose_exec sh -c 'dropdb -U "$POSTGRES_USER" --if-exists "$1"' sh "$SCRATCH_DB" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

compose_exec sh -c 'createdb -U "$POSTGRES_USER" "$1"' sh "$SCRATCH_DB"
created=1
< "$BACKUP_FILE" "${COMPOSE[@]}" exec -T "$POSTGRES_SERVICE" sh -c \
  'pg_restore --no-owner --no-acl -U "$POSTGRES_USER" -d "$1"' sh "$SCRATCH_DB"

echo "=== Restore drill: $BACKUP_FILE -> scratch DB $SCRATCH_DB ==="

if [[ -n "$EXPECTED_MARKER_TABLE" ]]; then
  if ! marker_raw="$(compose_psql "$SCRATCH_DB" \
      "SELECT \"$EXPECTED_MARKER_COLUMN\" FROM \"$EXPECTED_MARKER_TABLE\" LIMIT 1")"; then
    echo "ERROR: marker query failed for $EXPECTED_MARKER_TABLE.$EXPECTED_MARKER_COLUMN" >&2
    exit 1
  fi
  marker="$(printf '%s\n' "$marker_raw" | head -n 1 | tr -d '\r')"
  if [[ "$marker" != "$EXPECTED_MARKER_VALUE" ]]; then
    echo "ERROR: marker mismatch: expected='${EXPECTED_MARKER_VALUE}' actual='${marker:-<missing>}'" >&2
    echo "HINT: the marker table must hold exactly one row for the current drill; truncate and re-seed it, then take a new backup" >&2
    exit 1
  fi
  echo "marker_check=PASS table=$EXPECTED_MARKER_TABLE column=$EXPECTED_MARKER_COLUMN value=$marker"
fi

echo ""
echo "=== Row counts (scratch vs backup-bound snapshot) ==="

if ! restored_tables="$(compose_psql "$SCRATCH_DB" \
    "SELECT tablename FROM pg_tables WHERE schemaname='public' ORDER BY tablename")"; then
  echo "ERROR: could not list restored tables" >&2
  exit 1
fi
restored_tables="$(printf '%s\n' "$restored_tables" | tr -d '\r')"
snapshot_tables="$(sed -n '/^[^=].*\t[0-9][0-9]*$/p' "$SNAPSHOT_MANIFEST" | cut -f1)"
if [[ -z "$snapshot_tables" ]]; then
  echo "ERROR: manifest contains no table counts" >&2
  exit 1
fi
if ! diff -u <(printf '%s\n' "$snapshot_tables") <(printf '%s\n' "$restored_tables"); then
  echo "ERROR: restored table set differs from the backup-bound snapshot" >&2
  exit 1
fi

while IFS=$'\t' read -r table expected_count; do
  [[ -z "$table" ]] && continue
  if [[ ! "$table" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]]; then
    echo "ERROR: unsafe table identifier in manifest: $table" >&2
    exit 2
  fi
  if [[ ! "$expected_count" =~ ^[0-9]+$ ]]; then
    echo "ERROR: invalid row count in manifest for $table" >&2
    exit 2
  fi
  if ! actual_count="$(compose_psql "$SCRATCH_DB" "SELECT COUNT(*) FROM \"$table\"")"; then
    echo "ERROR: could not count table $table in the scratch database" >&2
    exit 1
  fi
  actual_count="$(printf '%s' "$actual_count" | tr -d '[:space:]\r')"
  printf '%-40s scratch=%-8s snapshot=%-8s\n' "$table" "$actual_count" "$expected_count"
  if [[ "$actual_count" != "$expected_count" ]]; then
    echo "ERROR: row count mismatch for $table (scratch=$actual_count snapshot=$expected_count)" >&2
    exit 1
  fi
done < <(sed -n '/^[^=].*\t[0-9][0-9]*$/p' "$SNAPSHOT_MANIFEST")

if [[ "$KEEP_SCRATCH_DB" == "1" ]]; then
  echo "scratch_db_retained=$SCRATCH_DB (KEEP_SCRATCH_DB=1)"
fi
echo ""
echo "=== Restore test PASSED ==="
echo "backup_file=$BACKUP_FILE"
echo "backup_sha256=$actual_sha"
echo "scratch_db=$SCRATCH_DB"
