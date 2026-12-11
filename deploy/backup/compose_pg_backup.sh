#!/usr/bin/env bash
set -euo pipefail

# Compose-aware PostgreSQL backup — canonical backup path for the pilot.
#
# PostgreSQL is private in the Compose deployment (no published host port), so
# every client command runs inside the `postgres` service. The host therefore
# needs no `pg_dump` binary; it only needs Docker + the Compose plugin and
# read/write access to BACKUP_DIR.
#
# Usage (from the repository checkout, stack already healthy):
#   COMPOSE_ENV_FILE=/home/llm-agent/compose.env deploy/backup/compose_pg_backup.sh
#
# Env:
#   COMPOSE_ENV_FILE       Compose interpolation env file (default: .env.compose.prod)
#   COMPOSE_FILE           Colon-separated compose files
#                          (default: docker-compose.yml:deploy/compose.prod.yml)
#   COMPOSE_PROJECT_NAME   Optional isolated project name (drills use this)
#   POSTGRES_SERVICE       Compose service running PostgreSQL (default: postgres)
#   BACKUP_DIR             Host directory for dump + checksum + manifest
#                          (default: /var/backups/llm-travel-agent)
#   RETAIN_COUNT           Keep the newest N dumps (default: 14)
#
# Artifacts (written as a set; the manifest appears last):
#   pg_backup_<UTC>.dump           custom-format archive
#   pg_backup_<UTC>.dump.sha256    "<sha256>  <basename>" for `sha256sum -c`
#   pg_backup_<UTC>.dump.manifest  backup_sha256= plus "<table>\t<rows>" per table,
#                                  counted from an isolated restore of this archive

BACKUP_DIR="${BACKUP_DIR:-/var/backups/llm-travel-agent}"
RETAIN_COUNT="${RETAIN_COUNT:-14}"
COMPOSE_ENV_FILE="${COMPOSE_ENV_FILE:-.env.compose.prod}"
COMPOSE_FILE="${COMPOSE_FILE:-docker-compose.yml:deploy/compose.prod.yml}"
COMPOSE_PROJECT_NAME="${COMPOSE_PROJECT_NAME:-}"
POSTGRES_SERVICE="${POSTGRES_SERVICE:-postgres}"

if [[ ! "$RETAIN_COUNT" =~ ^[1-9][0-9]*$ ]]; then
  # 0 would prune the backup this run just created.
  echo "ERROR: RETAIN_COUNT must be a positive integer, got: $RETAIN_COUNT" >&2
  exit 2
fi
if [[ ! -f "$COMPOSE_ENV_FILE" ]]; then
  echo "ERROR: compose env file not found: $COMPOSE_ENV_FILE (set COMPOSE_ENV_FILE)" >&2
  exit 2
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

# `docker compose exec -T` still attaches stdin, so every call that takes no
# piped input closes stdin. Without this, a psql call inside a `while read`
# loop consumes the loop's own input and silently truncates the table list.
compose_exec() {
  "${COMPOSE[@]}" exec -T "$POSTGRES_SERVICE" "$@" < /dev/null
}

if [[ -z "$("${COMPOSE[@]}" ps -q "$POSTGRES_SERVICE")" ]]; then
  echo "ERROR: compose service '$POSTGRES_SERVICE' is not running" >&2
  echo "HINT: bring the stack up first: docker compose --env-file \"$COMPOSE_ENV_FILE\" -f docker-compose.yml -f deploy/compose.prod.yml up -d" >&2
  exit 2
fi

# Fail closed on placeholder or missing database identity inside the container.
db_identity="$(compose_exec sh -c 'printf "%s\n%s\n" "${POSTGRES_USER:-}" "${POSTGRES_DB:-}"')"
db_user="$(sed -n 1p <<< "$db_identity")"
db_name="$(sed -n 2p <<< "$db_identity")"
for value in "$db_user" "$db_name"; do
  case "$value" in
    "") echo "ERROR: POSTGRES_USER and POSTGRES_DB must be set in the $POSTGRES_SERVICE service" >&2; exit 2 ;;
    *PLACEHOLDER*|*CHANGE_ME*|*changeme*)
      echo "ERROR: $POSTGRES_SERVICE service has a placeholder database identity: $value" >&2
      exit 2
      ;;
  esac
done

mkdir -p "$BACKUP_DIR"

stamp="$(date -u +%Y%m%dT%H%M%SZ)"
out_file="$BACKUP_DIR/pg_backup_${stamp}.dump"
checksum_file="$out_file.sha256"
manifest_file="$out_file.manifest"
work_file="$BACKUP_DIR/.pg_backup_${stamp}.dump.partial"
manifest_tmp="$BACKUP_DIR/.pg_backup_${stamp}.manifest.partial"
manifest_db="llm_backup_manifest_${stamp//[^[:alnum:]_]/_}"
finalized=0

if [[ -e "$out_file" || -e "$checksum_file" || -e "$manifest_file" ]]; then
  echo "ERROR: backup artifact already exists: $out_file" >&2
  exit 1
fi

cleanup() {
  # Runs on success and on any failure. Only the manifest database is ever
  # dropped, and a failure never leaves a dump without its manifest.
  compose_exec sh -c 'dropdb -U "$POSTGRES_USER" --if-exists "$1"' sh "$manifest_db" >/dev/null 2>&1 || true
  if (( finalized == 0 )); then
    rm -f "$work_file" "$manifest_tmp"
  fi
}
trap cleanup EXIT

compose_exec sh -c \
  'pg_dump -Fc --no-owner --no-acl -U "$POSTGRES_USER" -d "$POSTGRES_DB"' \
  > "$work_file"

if [[ ! -s "$work_file" ]]; then
  echo "ERROR: pg_dump produced an empty archive" >&2
  exit 1
fi
if ! "${COMPOSE[@]}" exec -T "$POSTGRES_SERVICE" sh -c 'pg_restore --list >/dev/null' < "$work_file"; then
  echo "ERROR: archive produced by pg_dump is not a readable custom-format dump" >&2
  exit 1
fi

hash="$(sha256sum "$work_file" | awk '{print $1}')"
if [[ ! "$hash" =~ ^[0-9a-f]{64}$ ]]; then
  echo "ERROR: could not compute a SHA-256 for $work_file" >&2
  exit 1
fi

compose_exec sh -c 'createdb -U "$POSTGRES_USER" "$1"' sh "$manifest_db"
< "$work_file" "${COMPOSE[@]}" exec -T "$POSTGRES_SERVICE" sh -c \
  'pg_restore --no-owner --no-acl -U "$POSTGRES_USER" -d "$1"' sh "$manifest_db"

printf 'backup_sha256=%s\n' "$hash" > "$manifest_tmp"
printf 'database=%s\n' "$db_name" >> "$manifest_tmp"
tables="$(compose_exec sh -c \
  'psql -U "$POSTGRES_USER" -d "$1" -tAc "SELECT tablename FROM pg_tables WHERE schemaname='"'"'public'"'"' ORDER BY tablename"' \
  sh "$manifest_db" | tr -d '\r')"
table_count=0
while IFS= read -r table; do
  [[ -z "$table" ]] && continue
  # Table names are interpolated into SQL, so refuse anything but a plain identifier.
  if [[ ! "$table" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]]; then
    echo "ERROR: refusing to record unsafe table name: $table" >&2
    exit 1
  fi
  count="$(compose_exec sh -c \
    'psql -U "$POSTGRES_USER" -d "$1" -tAc "$2"' sh "$manifest_db" "SELECT COUNT(*) FROM \"$table\"" \
    | tr -d '[:space:]\r')"
  if [[ ! "$count" =~ ^[0-9]+$ ]]; then
    echo "ERROR: invalid manifest count for $table" >&2
    exit 1
  fi
  printf '%s\t%s\n' "$table" "$count" >> "$manifest_tmp"
  table_count=$((table_count + 1))
done <<< "$tables"

if (( table_count == 0 )); then
  echo "ERROR: archive restored no public tables; refusing to record an empty manifest" >&2
  exit 1
fi

mv "$work_file" "$out_file"
printf '%s  %s\n' "$hash" "$(basename "$out_file")" > "$checksum_file"
mv "$manifest_tmp" "$manifest_file"
finalized=1

mapfile -t backups < <(ls -1t "$BACKUP_DIR"/pg_backup_*.dump 2>/dev/null || true)
if (( ${#backups[@]} > RETAIN_COUNT )); then
  for old in "${backups[@]:RETAIN_COUNT}"; do
    rm -f "$old" "$old.sha256" "$old.manifest"
  done
fi

echo "backup_path=$out_file"
echo "checksum_path=$checksum_file"
echo "manifest_path=$manifest_file"
echo "database=$db_name"
echo "tables_recorded=$table_count"
echo "retain_count=$RETAIN_COUNT"
