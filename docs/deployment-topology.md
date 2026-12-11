# First-user Deployment Topology Contract

Status: active canonical contract
Scope: single-node Docker Compose + PostgreSQL + Caddy pilot

> The first-user pilot is one Docker Compose stack. Use
> `deploy/README-deploy.md` and `docs/persistence-backups.md`; do not use
> historical systemd/SQLite instructions as an active deployment or restore path.

## Decision

The active topology is:
- single-node only
- one FastAPI API service/process
- Caddy in the Compose stack as the only public ingress
- PostgreSQL on the private Compose network
- process-local queue/state semantics (no distributed async guarantees)

## Supported Topology

1. Node and process model
- One Linux node/VM running `docker compose -f docker-compose.yml -f deploy/compose.prod.yml`.
- One API service/process; no additional app workers/processes for shared request handling.
- `API_IMAGE` must be a tested immutable registry digest. The production overlay must not build the API on the host.

2. Reverse proxy role
- Reverse proxy terminates TLS and serves as the public ingress.
- Canonical reverse proxy implementation: `deploy/Caddyfile` (see `docs/reverse-proxy-caddy.md`).
- Caddy forwards application traffic to the private Compose service `api:8000`.
- Reverse proxy keeps admin/debug routes non-public (for example restrict `/debug/*` to private network/operator access).

3. App process role
- FastAPI API service serves API endpoints and process-local async job queue.
- Async job contract remains single-worker/process-local.

4. Persistent database location
- PostgreSQL 16 is the canonical production database (`postgres:5432`).
- The named `postgres_data` volume is persistent; `DATABASE_URL` must use the `postgres` service, never SQLite.

5. Log destination
- App and proxy logs: container stdout/stderr plus Caddy's mounted access log; operator-managed retention applies.

6. Backup destination
- Database backup artifacts: `/var/backups/llm-travel-agent/` on the node.
- Off-host copy destination: platform-owner-managed backup target (object storage or equivalent durable remote store).

## Not Supported

- Multi-worker shared-state topology.
- Distributed async architecture (queue/state split across workers/nodes).
- Public debug/admin endpoints.
- Alternate production server stacks (for example Gunicorn worker-class paths).

## Operational Notes

- This contract is intentionally single-node and low-complexity.
- Systemd/SQLite text in older documents is retained for legacy installations only and is not an active deployment or restore path.
- If deployment needs move beyond single-node semantics, that is a separate explicit architecture phase.

Related operational contracts:
- Startup/readiness/liveness + smoke + failure matrix: `docs/startup-readiness-liveness.md`
- Reverse proxy/TLS/host/forwarded-header contract: `docs/reverse-proxy-caddy.md`
- Persistence + backup/restore contract: `docs/persistence-backups.md`
- Logging/monitoring defaults: `docs/logging-monitoring.md`
- Admin/debug exposure policy: the private-route rules in `deploy/Caddyfile`
- S1/S2 secrets + transport/API-surface hardening: `docs/security-s1-s2-hardening.md`
- Runtime/script classification and retained helper catalog: `docs/runtime-script-catalog.md`

## Phase 7D Exit Checklist (Explicit / Checkable)

7D is complete only when all checks below are done and evidenced for the target environment.

| Check | Evidence command or artifact | Pass criteria |
|---|---|---|
| Fresh machine deploy from docs | Topology + env contracts (`docs/deployment-topology.md`, `docs/environment-secrets-contract.md`) | Compose app, PostgreSQL, and Caddy come up on clean host without undocumented steps |
| HTTPS/proxy setup documented and tested | `docs/reverse-proxy-caddy.md`, `deploy/Caddyfile`, external `https://<domain>/health/live` | TLS terminates at Caddy; HTTP redirects to HTTPS; API remains private on the Compose network |
| Health/readiness semantics clear | `docs/startup-readiness-liveness.md`, `scripts/deploy_smoke.sh` | `/health/live` + `/health/ready` behave as documented; `/health/deep` treated as diagnostic |
| Backups and restore exist | `docs/persistence-backups.md`, `deploy/backup/compose_pg_backup.sh`, `deploy/backup/compose_pg_restore_test.sh` | Daily PostgreSQL dump + checksum + backup-bound manifest produced by the Compose wrapper (runs inside the private `postgres` service), restore drill documented and executed against a disposable database |
| Logging/monitoring defaults in place | `docs/logging-monitoring.md`, `monitoring/alerts.yml` | Operator has default log-level policy and minimum metric/alert checklist |
| Admin/debug exposure policy explicit | proxy rules in `deploy/Caddyfile` | `/debug/*` and diagnostic surfaces are not publicly exposed |
| End-to-end booking smoke in deployment env | `BASE_URL=https://<domain> scripts/deploy_smoke.sh` | Script exits success; `/ask` contract returns valid response payload |
