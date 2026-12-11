#!/usr/bin/env bash
set -euo pipefail

# PostgreSQL backup script for single-node production.
# See: deploy/README-deploy.md and docs/persistence-backups.md (PostgreSQL Compose section)
#
# Usage: deploy/backup/pg_backup.sh
# Env:
#   PGHOST              (default: localhost)
#   PGPORT              (default: 5432)
#   PGUSER              (placeholder: POSTGRES_USER)
#   PGPASSWORD          (placeholder: POSTGRES_PASSWORD)
#   PGDATABASE          (placeholder: POSTGRES_DB)
#   BACKUP_DIR          (default: /var/backups/llm-travel-agent)
#   RETAIN_COUNT         (default: 14)

BACKUP_DIR="${BACKUP_DIR:-/var/backups/llm-travel-agent}"
RETAIN_COUNT="${RETAIN_COUNT:-14}"
PGHOST="${PGHOST:-localhost}"
PGPORT="${PGPORT:-5432}"
PGUSER="${PGUSER:-PLACEHOLDER_PGUSER}"
PGPASSWORD="${PGPASSWORD:-PLACEHOLDER_PGPASSWORD}"
PGDATABASE="${PGDATABASE:-PLACEHOLDER_PGDATABASE}"

export PGHOST PGPORT PGUSER PGPASSWORD PGDATABASE

if [[ "$PGUSER" == "PLACEHOLDER_PGUSER" ]]; then
  echo "ERROR: PGUSER is a placeholder — set via environment." >&2
  exit 2
fi
if [[ "$PGPASSWORD" == "PLACEHOLDER_PGPASSWORD" ]]; then
  echo "ERROR: PGPASSWORD is a placeholder — set via environment." >&2
  exit 2
fi
if [[ "$PGDATABASE" == "PLACEHOLDER_PGDATABASE" ]]; then
  echo "ERROR: PGDATABASE is a placeholder — set via environment." >&2
  exit 2
fi

mkdir -p "$BACKUP_DIR"

stamp="$(date -u +%Y%m%dT%H%M%SZ)"
out_file="$BACKUP_DIR/pg_backup_${stamp}.dump"
manifest_file="$out_file.manifest"

if [[ -e "$out_file" || -e "$out_file.manifest" || -e "$out_file.sha256" ]]; then
  echo "ERROR: backup artifact already exists: $out_file" >&2
  exit 1
fi

pg_dump -Fc --no-owner --no-acl -f "$out_file"
checksum="$(sha256sum "$out_file")"
printf '%s\n' "$checksum" > "$out_file.sha256"

# Capture expected counts from this archive in an isolated temporary database.
# The manifest is therefore tied to the backup, not a later live-source query.
manifest_db="llm_backup_manifest_${stamp//[^[:alnum:]_]/_}"
createdb "$manifest_db"
cleanup_manifest() { dropdb --if-exists "$manifest_db" >/dev/null 2>&1 || true; }
trap cleanup_manifest EXIT
pg_restore --no-owner --no-acl -d "$manifest_db" "$out_file"
printf 'backup_sha256=%s\n' "${checksum%% *}" > "$manifest_file"
tables="$(psql -d "$manifest_db" -tAc "SELECT tablename FROM pg_tables WHERE schemaname='public' ORDER BY tablename")"
while IFS= read -r table; do
  [[ -z "$table" ]] && continue
  count="$(psql -d "$manifest_db" -tAc "SELECT COUNT(*) FROM \"$table\"")"
  [[ "$count" =~ ^[0-9]+$ ]] || { echo "ERROR: invalid manifest count for $table" >&2; exit 1; }
  printf '%s\t%s\n' "$table" "$count" >> "$manifest_file"
done <<< "$tables"

mapfile -t backups < <(ls -1t "$BACKUP_DIR"/pg_backup_*.dump 2>/dev/null || true)
if (( ${#backups[@]} > RETAIN_COUNT )); then
  for old in "${backups[@]:RETAIN_COUNT}"; do
    rm -f "$old" "$old.sha256" "$old.manifest"
  done
fi

echo "backup_path=$out_file"
echo "checksum_path=$out_file.sha256"
echo "manifest_path=$manifest_file"
echo "retain_count=$RETAIN_COUNT"
