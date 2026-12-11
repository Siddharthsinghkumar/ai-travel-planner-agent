# First-user Deploy Guide — llm-travel-agent

Host-agnostic (Ubuntu ARM or x86). Single-node canonical topology per
`docs/deployment-topology.md`.

This is the active deployment procedure. It deploys one Docker Compose stack
with PostgreSQL and Caddy; it does not use systemd, Uvicorn on the host, or
SQLite.

## 1. Prerequisites (operator-owned)

- [ ] Fresh Ubuntu VPS (Oracle Always-Free ARM or Hetzner CX22)
- [ ] SSH key pair generated, public key ready
- [ ] Domain name pointed to VPS IP (Cloudflare proxied)
- [ ] Cloudflare cache-bypass rules for `/ask` and `/jobs/*/events`
- [ ] Protected API env file prepared with required secrets and both pilot limits (see `docs/environment-secrets-contract.md`)
- [ ] Secret files prepared outside the checkout: PostgreSQL password and Grafana credentials, mode 600
- [ ] Tested immutable API image digest available as `API_IMAGE`

## 2. Host provisioning

```bash
scp deploy/provision.sh root@<VPS_IP>:/tmp/llm-travel-agent-provision.sh
ssh root@<VPS_IP> 'chmod +x /tmp/llm-travel-agent-provision.sh && /tmp/llm-travel-agent-provision.sh'
```

This installs: Docker, Docker Compose, ufw (22/80/443), fail2ban,
creates `llm-agent` user, and sets up directory structure.

## 3. Build frontend and stage server-side inputs

```bash
ssh llm-agent@<VPS_IP>
git clone <repo-url> ~/app
cd ~/app

# Download the CI artifact named exactly frontend-levasion-dist for the same
# commit/release being deployed, then stage its dist contents. Do not rebuild
# a different UI on the deployment host.
gh run download <run-id> --name frontend-levasion-dist --dir /tmp/frontend-levasion-dist
rm -rf frontend-levasion/dist
mv /tmp/frontend-levasion-dist frontend-levasion/dist

# Keep this protected Compose interpolation file and secret files outside
# ~/app (chmod 600). It contains paths plus DATABASE_URL; never commit it.
install -m 600 /dev/null /home/llm-agent/compose.env
# Edit /home/llm-agent/compose.env with API_IMAGE (tested immutable digest),
# API_ENV_FILE, DATABASE_URL, POSTGRES_USER, POSTGRES_DB,
# FRONTEND_DIST_DIR, BACKUP_DIR,
# POSTGRES_PASSWORD_FILE, GRAFANA_ADMIN_USER_FILE,
# GRAFANA_ADMIN_PASSWORD_FILE, TRAVEL_DOMAIN, and TLS_ACME_EMAIL.
export COMPOSE_ENV_FILE=/home/llm-agent/compose.env

# Deploy Caddy, API and PostgreSQL with the Compose production overlay.
docker compose --env-file "$COMPOSE_ENV_FILE" -f docker-compose.yml -f deploy/compose.prod.yml up -d
```

## 4. Backup Setup

PostgreSQL is private in the Compose stack, so the backup wrapper runs
`pg_dump`/`pg_restore` inside the `postgres` service. The host needs no
PostgreSQL client tools.

```bash
# Schedule the Compose-aware backup wrapper (daily, 02:30):
# /etc/cron.d/llm-travel-agent-backup
30 2 * * * llm-agent cd /home/llm-agent/app && COMPOSE_ENV_FILE=/home/llm-agent/compose.env BACKUP_DIR=/srv/levasion/backups /home/llm-agent/app/deploy/backup/compose_pg_backup.sh >> /var/log/llm-travel-agent-backup.log 2>&1

# Manual run now.
export COMPOSE_ENV_FILE=/home/llm-agent/compose.env
export BACKUP_DIR=/srv/levasion/backups
deploy/backup/compose_pg_backup.sh
```

Each run emits `pg_backup_<UTC>.dump`, `.dump.sha256` and `.dump.manifest` in
`$BACKUP_DIR`. Copy all three off-host. `deploy/backup/pg_backup.sh` and
`pg_restore_test.sh` are the legacy host-client scripts and cannot reach the
private Compose database.

## 5. Verification

```bash
# Smoke test
BASE_URL=https://<your-domain> scripts/deploy_smoke.sh

# Health check
curl -fsS https://<your-domain>/health/live
curl -fsS https://<your-domain>/health

# Create a PostgreSQL custom-format dump plus its checksum and manifest.
COMPOSE_ENV_FILE=/home/llm-agent/compose.env BACKUP_DIR=/srv/levasion/backups \
  deploy/backup/compose_pg_backup.sh
(cd /srv/levasion/backups && sha256sum -c "$(ls -1t pg_backup_*.dump.sha256 | head -1)")

# Restore-test an explicit dump into a scratch database. The dump's .manifest
# must sit beside it; an existing scratch database is refused and the wrapper
# drops only a database it created.
DUMP=$(ls -1t /srv/levasion/backups/pg_backup_*.dump | head -1)
COMPOSE_ENV_FILE=/home/llm-agent/compose.env \
SCRATCH_DB=llm_travel_restore_test \
EXPECTED_MARKER_TABLE=restore_drill_marker \
EXPECTED_MARKER_COLUMN=value \
EXPECTED_MARKER_VALUE='<marker value>' \
  deploy/backup/compose_pg_restore_test.sh "$DUMP"
# Expected: marker_check=PASS, per-table scratch/snapshot counts, "=== Restore test PASSED ==="
```

## 6. Schema changes and rollback

Startup calls `init_db()`, which creates missing tables and adds a fixed list of
columns. It does not alter existing tables, so any other schema change is an
operator step taken after a backup:

```bash
# Pre-deploy backup first, then deploy the tested image.
deploy/backup/compose_pg_backup.sh
docker compose --env-file "$COMPOSE_ENV_FILE" -f docker-compose.yml -f deploy/compose.prod.yml up -d

# Optional operator-run pilot migration (prints "pilot schema version 1").
docker compose --env-file "$COMPOSE_ENV_FILE" -f docker-compose.yml -f deploy/compose.prod.yml \
  exec -T api python -m core.pilot_schema_migrations --confirm-pilot-migration

# Record the image reference currently running before replacing it.
docker inspect --format '{{.Config.Image}}' \
  "$(docker compose --env-file "$COMPOSE_ENV_FILE" -f docker-compose.yml -f deploy/compose.prod.yml ps -q api)"

# Code-only rollback to the prior tested digest; the database is untouched.
START=$(date -u +%s)
API_IMAGE=<registry>/llm-travel-agent@sha256:<prior-digest> \
  docker compose --env-file "$COMPOSE_ENV_FILE" -f docker-compose.yml -f deploy/compose.prod.yml up -d api
curl -fsS https://<your-domain>/health/live
echo "rollback_elapsed_seconds=$(( $(date -u +%s) - START ))"
```

Record the prior `API_IMAGE` digest and the elapsed recovery time with every
release. A schema-breaking rollback restores the pre-deploy dump and the
matching prior image together. Full procedure with off-host copy, incident
restore and negative drill cases: `docs/persistence-backups.md`.

## 7. Monitoring

Grafana and Prometheus are private Compose services; use an operator SSH
tunnel, not a public `/grafana` route. Prometheus scrapes the API metrics
server at `api:8765` within the Compose network.
