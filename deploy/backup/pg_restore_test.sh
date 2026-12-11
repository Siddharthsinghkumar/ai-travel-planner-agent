#!/usr/bin/env bash
set -euo pipefail

# Restore-test script — restore into an isolated scratch DB, verify a captured
# source snapshot, and optionally verify a known marker value.
# See: docs/persistence-backups.md (A1 restore test).
#
# Usage: deploy/backup/pg_restore_test.sh <backup_file.dump>
# Env:
#   PGHOST                    (default: localhost)
#   PGPORT                    (default: 5432)
#   PGUSER                    (placeholder: POSTGRES_USER)
#   PGPASSWORD                (required for password auth)
#   PGDATABASE                (source DB, default: llm_travel)
#   EXPECTED_MARKER_TABLE     (optional; e.g. pilot_restore_marker)
#   EXPECTED_MARKER_COLUMN    (default: value)
#   EXPECTED_MARKER_VALUE     (required when EXPECTED_MARKER_TABLE is set)
#   DROP_EXISTING_SCRATCH_DB   (default: 0; set to 1 only for an explicit reset)
#   KEEP_SCRATCH_DB            (default: 0; set to 1 to retain a newly-created DB)
#   SNAPSHOT_MANIFEST          (default: <backup_file>.manifest; created by pg_backup.sh)

PGHOST="${PGHOST:-localhost}"
PGPORT="${PGPORT:-5432}"
PGUSER="${PGUSER:-PLACEHOLDER_PGUSER}"
PGPASSWORD="${PGPASSWORD:-PLACEHOLDER_PGPASSWORD}"
PGDATABASE="${PGDATABASE:-llm_travel}"
SCRATCH_DB="${SCRATCH_DB:-llm_travel_restore_test}"
EXPECTED_MARKER_TABLE="${EXPECTED_MARKER_TABLE:-}"
EXPECTED_MARKER_COLUMN="${EXPECTED_MARKER_COLUMN:-value}"
EXPECTED_MARKER_VALUE="${EXPECTED_MARKER_VALUE:-}"
DROP_EXISTING_SCRATCH_DB="${DROP_EXISTING_SCRATCH_DB:-0}"
KEEP_SCRATCH_DB="${KEEP_SCRATCH_DB:-0}"

for identifier in "$SCRATCH_DB" "$EXPECTED_MARKER_TABLE" "$EXPECTED_MARKER_COLUMN"; do
  if [[ -n "$identifier" && ! "$identifier" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]]; then
    echo "ERROR: unsafe SQL identifier: $identifier" >&2
    exit 2
  fi
done

export PGHOST PGPORT PGUSER PGPASSWORD PGDATABASE

if [[ "$PGUSER" == "PLACEHOLDER_PGUSER" ]]; then
  echo "ERROR: PGUSER is a placeholder — set via environment." >&2
  exit 2
fi
if [[ "$PGPASSWORD" == "PLACEHOLDER_PGPASSWORD" ]]; then
  echo "ERROR: PGPASSWORD is a placeholder — set via environment." >&2
  exit 2
fi

created_scratch=0
cleanup() {
  if (( created_scratch == 1 )) && [[ "$KEEP_SCRATCH_DB" != "1" ]]; then
    dropdb --if-exists "$SCRATCH_DB" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

BACKUP_FILE="${1:-}"
if [[ -z "$BACKUP_FILE" || ! -f "$BACKUP_FILE" ]]; then
  echo "Usage: $0 <backup_file.dump>" >&2
  echo "ERROR: backup file not found: ${BACKUP_FILE:-<none>}" >&2
  exit 2
fi

echo "=== Restore test: $BACKUP_FILE -> scratch DB $SCRATCH_DB ==="

SNAPSHOT_MANIFEST="${SNAPSHOT_MANIFEST:-$BACKUP_FILE.manifest}"
if [[ ! -f "$SNAPSHOT_MANIFEST" ]]; then
  echo "ERROR: backup-bound snapshot manifest not found: $SNAPSHOT_MANIFEST" >&2
  exit 2
fi
expected_sha="$(sed -n 's/^backup_sha256=//p' "$SNAPSHOT_MANIFEST")"
actual_sha="$(sha256sum "$BACKUP_FILE" | awk '{print $1}')"
if [[ -z "$expected_sha" || "$expected_sha" != "$actual_sha" ]]; then
  echo "ERROR: backup-bound manifest checksum mismatch" >&2
  exit 1
fi

# Never destroy a fixed-name scratch database unless explicitly requested.
scratch_exists="$(psql -d "$PGDATABASE" -tAc "SELECT 1 FROM pg_database WHERE datname='$SCRATCH_DB'" 2>/dev/null || true)"
if [[ "$scratch_exists" == "1" ]]; then
  if [[ "$DROP_EXISTING_SCRATCH_DB" != "1" ]]; then
    echo "ERROR: scratch database already exists: $SCRATCH_DB (set DROP_EXISTING_SCRATCH_DB=1 to reset it explicitly)" >&2
    exit 3
  fi
  dropdb "$SCRATCH_DB"
fi
createdb "$SCRATCH_DB"
created_scratch=1

pg_restore --no-owner --no-acl -d "$SCRATCH_DB" "$BACKUP_FILE"

if [[ -n "$EXPECTED_MARKER_TABLE" ]]; then
  actual_marker="$(psql -d "$SCRATCH_DB" -tAc \
    "SELECT \"$EXPECTED_MARKER_COLUMN\" FROM \"$EXPECTED_MARKER_TABLE\" LIMIT 1" \
    2>/dev/null || true)"
  if [[ "$actual_marker" != "$EXPECTED_MARKER_VALUE" ]]; then
    echo "ERROR: marker mismatch: expected='${EXPECTED_MARKER_VALUE}' actual='${actual_marker:-<missing>}'" >&2
    exit 1
  fi
  echo "marker_check=PASS table=$EXPECTED_MARKER_TABLE value=$actual_marker"
fi

echo ""
echo "=== Row counts (scratch vs backup-bound snapshot) ==="

SCHEMA="public"
scratch_tables="$(psql -d "$SCRATCH_DB" -tAc "SELECT tablename FROM pg_tables WHERE schemaname='$SCHEMA' ORDER BY tablename")"
snapshot_tables="$(awk -F '\t' 'NF == 2 {print $1}' "$SNAPSHOT_MANIFEST")"
if ! diff -u <(printf '%s\n' "$snapshot_tables") <(printf '%s\n' "$scratch_tables"); then
  echo "ERROR: restored table set differs from captured source snapshot" >&2
  exit 1
fi

if [[ -z "$scratch_tables" ]]; then
  echo "ERROR: no tables found in scratch DB" >&2
  exit 1
fi

while IFS=$'\t' read -r tbl expected_count; do
  [[ -z "$tbl" ]] && continue
  scratch_count="$(psql -d "$SCRATCH_DB" -tAc "SELECT COUNT(*) FROM \"$tbl\"" 2>/dev/null || echo "ERROR")"
  printf "%-40s scratch=%-8s snapshot=%-8s\n" "$tbl" "$scratch_count" "$expected_count"
  if [[ "$scratch_count" == "ERROR" ]]; then
    echo "ERROR: could not count table $tbl (scratch=$scratch_count)" >&2
    exit 1
  fi
  if [[ "$scratch_count" != "$expected_count" ]]; then
    echo "ERROR: row count mismatch for $tbl (scratch=$scratch_count snapshot=$expected_count)" >&2
    exit 1
  fi
done < <(sed -n '/^[^=].*\t[0-9][0-9]*$/p' "$SNAPSHOT_MANIFEST")

echo ""
echo "=== Restore test PASSED ==="
