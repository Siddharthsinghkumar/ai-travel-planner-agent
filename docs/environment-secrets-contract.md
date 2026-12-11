# Environment and Secrets Contract

Status: active canonical contract
Scope: server-side environment and secret ownership for the first-user Compose topology

## Canonical Configuration Source

- Local development: root `.env` (from `.env.example`).
- Production: server-side injection through the protected `API_ENV_FILE` and Compose secret files. Do not copy secrets into the repository checkout.
- Do not commit real secrets to repo files.

Related references:
- `docs/deployment-topology.md` (topology contract)
- `CONFIG.md` (broader runtime variable catalog, including legacy compatibility notes)
- `docs/security-s1-s2-hardening.md` (canonical S1/S2 secrets + transport/API-surface policy)

## Required and Optional Variables

### Required for canonical production deployment

| Variable | Required | Secret | Purpose | Default if omitted | Startup behavior if omitted |
|---|---|---|---|---|---|
| `DATABASE_URL` | Yes (contract) | No | PostgreSQL URL using Compose host `postgres` | No SQLite fallback is canonical | Process may start but deployment is invalid until PostgreSQL URL is set |
| `ADMIN_TOKEN` | Yes (contract) | Yes | Auth gate for admin/debug endpoints | No default token | Process still starts; admin/debug routes reject access (`403`) |
| `ALLOWED_ORIGINS` | Yes (contract) | No | CORS allowlist for frontend/proxy origins | localhost dev origins | Process still starts; default dev origins may be wrong for production clients |
| `SERPAPI_KEY_n` (`SERPAPI_KEY_1`+) | Yes for live flight/booking | Yes | SerpApi flight + booking resolver access | none | Process still starts; live flight/booking requests degrade/fail due to no usable SerpApi key |

### Required only for specific runtime modes/features

| Variable | Required when | Secret | Purpose | Default if omitted | Startup behavior if omitted |
|---|---|---|---|---|---|
| `GEMINI_KEY_n` | `LLM_MODE` uses cloud + Gemini configured | Yes | Gemini cloud LLM access | none | Process still starts; Gemini provider unusable |
| `OPENAI_KEY_n` | `LLM_MODE` uses cloud + OpenAI configured | Yes | OpenAI cloud LLM access | none | Process still starts; OpenAI provider unusable |
| `WEATHER_KEY_n` | Live weather enrichment expected | Yes | OpenWeather access | none | Process still starts; weather path degrades/fails upstream |
| `AUTH_BEARER_TOKENS` | Pilot invites or protected booking surfaces are enabled | Yes (user tokens) | Scoped `principal_id:token` pairs for the static-bearer principal seam | none | Process still starts; protected booking routes reject unauthenticated requests |
| `PILOT_SERPAPI_MONTHLY_ATTEMPT_LIMIT` | Pilot-wide provider spend cap is enabled | No (integer limit) | Maximum outbound SerpAPI search/booking/probe attempts per UTC month | unset (no cap; current local behavior) | Process starts; once a positive cap is reached provider calls are denied with 429. Invalid or negative values fail closed. |
| `PILOT_TRAVELER_MONTHLY_ATTEMPT_LIMIT` | Per-traveler pilot cap is enabled | No (integer limit) | Maximum attempts per traveler per UTC month; must not exceed pilot cap | unset (no cap) | Process starts; invalid/negative values fail closed and over-limit calls are denied |

### Optional baseline variables

| Variable | Required | Secret | Purpose | Default if omitted | Startup behavior if omitted |
|---|---|---|---|---|---|
| `LLM_MODE` | Optional | No | Routing mode | `ollama_first` | Process starts with default mode |
| `USE_CLOUD_LLM` | Optional | No | Cloud enable/disable admin gate | enabled | Process starts; cloud may still be unusable without keys |
| `CLOUD_PROVIDER_CHAIN` / `CLOUD_PROVIDER` | Optional | No | Cloud provider ordering/default | defaults to `gemini` | Process starts with default provider chain |
| `OLLAMA_BASE_URL` | Optional | No | Local Ollama endpoint | `http://localhost:11434` | Process starts; may degrade if Ollama unreachable |
| `LOG_LEVEL` | Optional | No | Log verbosity | `INFO` | Process starts with default log level |
| `KEY_ENV_MONITOR_TICK` | Optional | No | Key refresh cadence (seconds) | `60` | Process starts with default cadence |

### Non-canonical runtime toggles (diagnostic/manual only)

These are intentionally omitted from `.env.example` and canonical deployment setup:

| Variable | Category | Why non-canonical |
|---|---|---|
| `ASYNC_JOB_REQUIRE_SINGLE_WORKER` | Runtime safety override | Default `true` already enforces contract; set only for targeted diagnostics |
| `ALLOW_UNSAFE_ASYNC_JOBS` | Runtime safety override | Unsafe bypass for lab-only diagnostics; never required for production setup |
| `KEY_MANAGER_LOCK_BACKEND` | Runtime internals tuning | Canonical topology is single-node file-lock path; backend switching is non-canonical |
| `KEY_MANAGER_LOCK_PATH` | Runtime internals tuning | Optional local lock-path override only |
| `KEY_MANAGER_LOCK_TTL_SECONDS` | Runtime internals tuning | Redis-lock TTL tuning; non-canonical for single-node file-lock default |
| `KEY_MANAGER_REDIS_URL` | Unsupported topology-related tuning | Relevant only for redis lock backend, which is outside canonical topology |
| `KEY_MANAGER_LOCK_NAME` | Unsupported topology-related tuning | Relevant only for redis lock backend, which is outside canonical topology |

`ALLOWED_ORIGINS` hardening note:
- Must be explicit `scheme://host[:port]` origins.
- Wildcard `*` is intentionally not accepted by runtime CORS parsing.
- Invalid entries are ignored.

## Startup Failure Behavior (Current Runtime)

The current runtime is intentionally startup-resilient:
- Missing provider keys do not hard-stop startup.
- Missing `DATABASE_URL` does not necessarily hard-stop startup, but a local SQLite path is invalid for this production contract.
- Missing `ADMIN_TOKEN` does not hard-stop startup; admin/debug endpoints remain access-denied.
- External-provider readiness is reflected via health/status endpoints (`/health`, `/health/deep`, `/llm/options`) rather than startup crash.

Important implication:
- Production operators must treat the required-contract table above as deployment policy, because many misconfigurations degrade at runtime instead of terminating process startup.
- Both pilot limits must be set explicitly in staging and production, for example `PILOT_SERPAPI_MONTHLY_ATTEMPT_LIMIT=100` and `PILOT_TRAVELER_MONTHLY_ATTEMPT_LIMIT=5`.

## Secrets Contract

1. Secret sources
- Secrets must come from server-side managed injection or protected environment files owned by operations. For Compose, set `API_ENV_FILE`, `POSTGRES_PASSWORD_FILE`, `GRAFANA_ADMIN_USER_FILE`, and `GRAFANA_ADMIN_PASSWORD_FILE` to host paths outside version control.
- Do not store real secrets in committed `.env` files, docs, tests, or screenshots.

2. Secret vs non-secret boundary
- Secret: `*_KEY_n`, `ADMIN_TOKEN`, provider credentials/tokens, pilot invite tokens in `AUTH_BEARER_TOKENS`.
- Non-secret: mode flags, timeouts, CORS origins, non-sensitive URLs/paths.
- Pilot tokens are server-side user credentials. The browser must receive them at runtime and send `Authorization: Bearer ...`; never embed them in `VITE_*` build variables.

3. Rotation ownership (role-based)
- Rotation owner: deployment operator / platform owner.
- Application owner provides required variable list, validates app behavior after rotation, and coordinates rollout timing.

Detailed rotation and leak-response procedures:
- `docs/security-s1-s2-hardening.md` (`S1.4 Rotation Procedure`, `S1.5 Secret Leak Incident Procedure`)

## Deprecated / Non-Canonical Variables

- Legacy single-key vars (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`) are compatibility-only and not canonical.
- Legacy control vars (`LLM_PRIORITY`, `LLM_PREWARM`) are non-canonical for current startup path.
- Docker/validation-only env files (`.env.laptopdocker`, `.env.tmp`) are not canonical production env sources.
- Frontend `VITE_*` build variables must never contain server secrets.
