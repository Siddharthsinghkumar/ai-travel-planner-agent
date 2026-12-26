# L’ÉVASION execution plan for Luna

Use this alongside the [first-user roadmap](../ROADMAP-TO-FIRST-USERS.md). The first release serves a free flight search, compares real options and opens a provider for the selected itinerary. Paid trip watches become an experiment after travelers show repeat use.

## How to run a work order

Give GPT-6 Luna or GPT-5.6 Luna one numbered row below, its prerequisite rows, the named files and the acceptance check. Give it the following prompt with the row pasted in:

> Read the named files and their immediate callers. State the observed input and output contract. Implement the smallest change that meets this row's acceptance check. Use fictional trips, isolated storage and fake provider responses for local checks. Preserve existing local work. Return the files changed, exact checks and outcomes, one failure case you exercised and the remaining dependency. Stop at the completion boundary for this row.

The reviewer should read the diff against the real caller and API, rerun the check from a clean fixture, and try one case that would have fooled the old implementation. Record **accepted locally**, **needs changes**, **blocked** or **verified on staging** with the evidence. A browser fixture can prove that the right link is rendered. A live browser landing is separate release evidence. Use file-scoped diffs when reviewing this checkout because it contains other work.

## Work orders in dependency order

Rows 1–3 can proceed together against the legacy API contract. Customer discovery can begin immediately. Rows 4–12 describe subsequent work. The deployment and pilot outcomes depend on the owner’s accounts, budget and users.

| Order | Deliverable and files to start from | Reviewer acceptance check |
|---|---|---|
| 1 · Carry the traveler's search | In `frontend-levasion/src/pages/{Explore,Planner}.tsx` and `src/hooks/useStreamingPlan.tsx`, pass the editable query into `POST /ask?stream=true`. Read the stream examples in `tests_slow/test_streaming.py`. | Submit one route, edit it to a different destination and inspect the outgoing JSON. Interrupt the stream or return an error. Only a completed, usable response can expose flight actions. |
| 2 · Open the selected flight | Use `frontend/src/App.tsx`, `api/routes_booking_tracking.py`, and the new UI's types. Render provider flight details. Resolve one selected row via the existing endpoint, or use its ready handoff. | Choose the second of two flights. Match its ID/token, route and date with the request. A ready link skips a lookup. Missing context or a refused handoff leaves an actionable message and no misleading checkout. |
| 3 · Make the browser check meaningful | Replace the navigation-only assertion in `frontend-levasion/tests/e2e/app.spec.ts`. Configure local-only Playwright in `playwright.config.ts`. | Run the same specification on the original UI and the candidate. The original must fail the edited-query case. The candidate must pass without provider credentials. Confirm that the production build and lint also pass. |
| 4 · Close credential and packaging exposure | Review names and tracking status of env files. Work on `.gitignore`, `.dockerignore` and the client/server auth contract. Keep any active pilot identity on the server, or issue scoped, revocable user credentials. The owner handles revocation of any previously exposed real credential. | Use harmless sentinel strings to check browser bundles and the Docker context. Confirm a signed-in pilot user can resolve a handoff, and a denied user sees the correct message. Never attach credential values to the review. |
| 5 · Meter pilot costs | Trace search, booking resolution and background polling in `tools/airline_api.py`, `tools/price_tracker.py` and `core/metrics.py`. Count provider usage and useful results, including retries. Write down how counts reconcile with a provider invoice. | Using a counting fake, compare two searches, one selected lookup, one retry and one watch poll to recorded totals. No query text, booking tokens or user IDs appear as metric labels. |
| 6 · Bound free usage | After row 5, add a server-side allowance at chargeable provider calls. Set a pilot-wide monthly ceiling, per-user allowance and watch expiry. Read the owner's spending limit from configuration. | With an allowance of two, issue three requests including concurrent ones. The extra call stays local, the UI gives a reset time, and a restart preserves the monthly count. |
| 7 · Package the exact revision | Refresh Python locks against actual runtime imports including LangGraph/structlog. Update `Dockerfile` and the new frontend build using the npm lock. Keep artifact inputs explicit. | Build from a clean checkout, import the API, load a production frontend route and record commit plus image digest. Inspect the image contents for local config and generated data. |
| 8 · Wire release checks | In `.github/workflows/ci.yml` run new UI lint/build, row 3, and existing fast and PostgreSQL suites. Label mock evals accurately. Validate the release workflow uses the tested revision and scans the candidate image before promotion. | A failing UI assertion prevents promotion. The artifact tested, scanned and promoted has one digest. Keep logs from the actual CI run when available. |
| 9 · Reconcile ingress and storage | From `docker-compose.yml`, `deploy/compose.prod.yml`, `deploy/Caddyfile` and `docs/deployment-topology.md`, describe and implement one VM, one API worker, PostgreSQL and Caddy. Serve compiled SPA and route API requests through the same origin. | Cold-start with synthetic config. Check direct SPA refresh, proxy streaming, API readiness and private database/monitoring ports. Verify the rendered Compose configuration. |
| 10 · Prove recovery | Review `deploy/backup/pg_backup.sh`, `pg_restore_test.sh` and `scripts/deploy_smoke.sh`. Restore into an isolated scratch database and compare a **known snapshot**. Make the script fail on missing tables or mismatched expected data. | Seed a marker, back up, restore and verify it. Deliberately use a bad fixture and require failure. Demonstrate rollback of the application to its prior digest and log elapsed recovery time. |
| 11 · Verify a real handoff | After rows 4–10, use an owner-approved staging host, authorized provider quota and the exact release artifact. Run one future-dated query through the public UI. | Record sanitized evidence of matching route, date, chosen flight, provider browser landing, billed calls and elapsed time. Keep credentials and one-time URLs out of evidence. A degraded result requires another run before inviting users. |
| 12 · Decide whether to expand or charge | Use the cohort and break-even section of the roadmap. Keep a short ledger of real searches, suitable provider opens, return visits, spend and abandonment reasons. | After about 20 opt-in travelers, show counts with denominators and observed cost per useful search. If repeat users ask for monitoring, trial a one-trip watch manually at a disclosed price. Decide from payments, refunds and contribution after free-user costs. |

**Owner work in parallel.** Ask five people already planning domestic trips to show how they choose a flight around a fixed time. Capture the constraint they cared about, their current workaround and whether they want to try the pilot. Agree a monthly cap before connecting metered providers. Actual traveler interviews, approval to spend, provider landing and receipts each need their own evidence.

## Assigning the remaining work to a small model

Give each arrow below to Luna as a **new assignment**. Supply the last accepted diff, a fixture or failure to reproduce, and the one acceptance check for that step. The reviewer decides whether to merge assignments that touch the same files. If a worker needs to change the public API or a second service, it should return the evidence for that decision before editing both.

| Order | Sequence of individually reviewable changes |
|---|---|
| 4 | Inventory tracked credential-bearing filenames without printing values → exclude local files from build inputs and prove with a sentinel → implement the agreed pilot sign-in or server-side identity flow → verify a guest denial and an invited traveler's handoff. Record owner-managed rotation separately. |
| 5–6 | Count one provider operation including retries → meter handoff and watch operations → persist and atomically reserve the pilot allowance → enforce per-user limits and watch expiry → prove restart and concurrency behavior. Use synthetic counters and a monthly cap of two calls in review. |
| 7–8 | Reconcile runtime imports and lock → build one clean API image → compile the UI with its lockfile → add local checks to CI → promote by tested digest. A local green run and a remote CI run get separate entries. |
| 9–10 | Render the Compose topology → verify SPA refresh and streamed API traffic through Caddy → verify private service ports → restore a known database snapshot → demonstrate rollback. Keep each drill on isolated data. |
| 11–12 | Check the release on staging → verify arrival at the provider for one selected flight → capture anonymous counts for search, useful result, provider open and return → review the first 20 invites → test one disclosed watch price only if travelers return and ask for monitoring. |

Give the reviewer the candidate revision and exact command for each result. If a test passes against the old broken code as well, add a meaningful assertion before accepting it. For paid experiments, keep the denominator, net receipts and operating costs together so a successful provider click cannot be counted as a sale.

## First implementation review

The current review record is below. Future reviews should record the base revision, reviewed files, commands and results, reviewer changes, and the next unverified behavior.

### Work orders 1–3, reviewed 2026-12-10

**Base revision:** `f6f8c34` (`dev`). Existing uncommitted work was preserved; only the two fixes below were applied during review.

**Reviewed files:** `frontend-levasion/src/pages/{Explore,Planner}.tsx`, `src/hooks/useStreamingPlan.tsx`, `src/components/FlightResults.tsx` (new, untracked), `src/lib/api.ts`, `src/App.tsx`, `tests/e2e/app.spec.ts`, `playwright.config.ts`.

**Commands and results** (run in `frontend-levasion/` against local fixtures):

| Command | Result |
|---|---|
| `npm run lint` | Failed first: `react-hooks/refs` in `FlightResults.tsx`. Passed after fix (`exit 0`). |
| `npm run build` | Passed: `tsc -b && vite build`, 1796 modules, `dist/` emitted. |
| `npx --no-install playwright test --reporter=line` | First run 5 passed / 1 failed. After test fix: **6 passed** (2.4s). |

**Journey evidence from the passing suite:**

- Explore submits the typed query through router state; Planner pre-fills and POSTs `{ user_query }`. The suite asserts exactly two `POST /ask?stream=true` bodies matching the two submitted texts and no `/v2/ask` request.
- Editing the draft without submitting does not change search context. Selecting the second row (`SA 204`) sends a handoff body matching that flight (including `booking_token`) with the originally submitted `DEL → FCO` and `2027-04-12`.
- A `booking_ready` flight renders its provider link immediately; zero `/booking/handoff/resolve` calls.
- A truncated stream produces one request, no retry, an alert and no flight cards.
- Structured provider error, no-flights and a denied handoff each show a clear message and no provider link.

**Defects fixed:**

1. `FlightResults.tsx` wrote `latestProps.current` during render, failing lint. The assignment moved into `useEffect([plan, query])`; async guards still read the latest props.
2. The ready-link test clicked `resolve-provider` on a `booking_ready` row, but the component correctly renders the link directly with zero lookups. The assertion now requires no resolve button, the provider link, and zero handoff calls.

**Remaining gaps:** local fixtures prove client behavior only. No real provider landing (row 11 staging evidence). Non-ready handoffs still depend on the backend booking bearer token (row 4). No provider-quota/cost evidence (rows 5–6). Playwright runs the Vite dev server, not the production artifact through Caddy (rows 7–9). These checks are not yet CI gates (row 8).

### Order 4 credential and pilot-auth review, 2026-12-10

**Base:** `f6f8c34` (`dev`) plus the uncommitted order 1–3 work. Nothing deployed.

**Credential decisions (values withheld):**

- `frontend/.env` → `VITE_AUTH_TOKEN`: treated as exposed. Compared privately with local `AUTH_TOKEN`, `ADMIN_TOKEN`, `AUTH_BEARER_TOKENS` and `AUTH_BEARER_TOKENS_JSON`: no match, so no local service accepted it. The key was removed from the local untracked file; `git ls-files` reports zero tracked files containing it. Git history still holds the old value, so rotate it at any external deployment that used the same value.
- `.env.example` → `DATABASE_URL`: the password matched a common placeholder and the nonlocal host was unreachable, so a working credential could not be proven. The example value was replaced with `CHANGE_ME`. The owner should confirm that host is retired or rotate it if it is live.

**Pilot auth (existing seam, no new auth system):**

- Invites are server-side `AUTH_BEARER_TOKENS=principal_id:token,...` entries resolved by `core/auth.py`. `.env.example` now documents the empty key. Service/provider keys stay in server env and are never built into the client.
- `tests/test_pilot_handoff_auth.py` uses one fake invite token and one fixture flight. It replaces `build_booking_handoff_url` with a ready fixture and makes the provider resolver raise if called.

**Exact checks and results:**

| Command | Result |
|---|---|
| `venv/bin/python -m pytest tests/test_pilot_handoff_auth.py -q` | **2 passed.** Guest → `401` `booking_handoff_auth_required`; invited → `200` `success=true`, fixture `handoff_url`, `auth_mode=authenticated_token`, `owner_principal_id=invited_traveler`; resolver calls 1, provider calls 0. |
| `venv/bin/python -m pytest tests/test_booking_handoff.py -q` | **10 passed.** No regression in handoff resolution. |
| `npm run lint` (frontend-levasion) | Exit 0. |
| `npm run build` (frontend-levasion) | Exit 0. |
| `npx --no-install playwright test --reporter=line` | **7 passed** for the mocked suite including the guest-`401` case; **8 passed** after the real-auth browser proof below. |
| Private Docker `COPY` probe | `frontend/.env`, nested `node_modules`/`dist` and `test_venv` excluded; `docs/` still in context. |
| Private token scan | Old `VITE_AUTH_TOKEN` matched no local auth variable and appears in zero tracked files. |
| Private DB probe | Example `DATABASE_URL` unreachable; password classified as a common placeholder. |

### Order 4 browser proof, 2026-12-10

- `FlightResults.tsx` shows an invite-token field only after an auth denial. Saving calls the existing `setConfiguredAuthToken` helper and retries the same row without repeating the search. A `Clear invite` action calls `clearConfiguredAuthToken`, aborts in-flight lookups and resets row state.
- The token lives in `localStorage` only. It is not placed in URLs or build variables, not logged, and not added to provider links.
- `tests/pilot_server.py` serves the real app and the real `/booking/handoff/resolve` auth route on `127.0.0.1:8010`; only the provider resolver is stubbed. `frontend-levasion/tests/e2e/pilot-auth.spec.ts` stubs `/ask` and lets the handoff request reach that server.

| Command | Result |
|---|---|
| `npx --no-install playwright test tests/e2e/pilot-auth.spec.ts --reporter=line` | **1 passed** (4.3s). Guest → `401`, no link; invite retry → `200`, `https://book.example.test/sa-204`, `best_flight.flight_no=SA 204`, `owner_principal_id=invited_traveler`; clear → fresh `401`. One `/ask`, zero external requests, token absent from URL and console. |
| `npx --no-install playwright test --reporter=line` | **8 passed** (4.0s). |
| `npm run lint` (frontend-levasion) | Exit 0. |
| `npm run build` (frontend-levasion) | Exit 0. |

**Remaining gaps:** The invite flow is pilot-token entry, not account sign-in; tokens live in browser storage and are cleared manually. The browser proof stubs flight search and the provider resolver, so real provider landing remains row 11. Rotation of any externally deployed copy of the old token is owner-owned. The bundled `test_venv` cannot load pytest (broken `requests`/`langsmith`), so backend checks used the root `venv`. The legacy `frontend/` still has pre-existing TypeScript/lint errors in `App.tsx`. Nothing was deployed.

### Order 5 flight-search metering, 2026-12-10

**Call path traced from `/ask`:**

`POST /ask` (`api/app.py:1788`) → `planner_agent.plan_trip` (`api/app.py:2156`/`2275`) → `_shared_cached_search` (`agents/planner_agent.py:3473`) → `_call_flight_tool_safe` (`agents/planner_agent.py:4092`) → `search_flights` (`tools/airline_api.py:591`) → planner cache hit returns without a provider call; otherwise the `_flight_cache` check (`tools/airline_api.py:733`) returns without a provider call; otherwise `_request_with_key_rotation` (`:761`) → `client.get("https://serpapi.com/search")` (`:795`). Each loop iteration increments `total_attempts` (`:793`) and updates `attempt_stats` (`:794`). A round-trip or multi-leg plan can invoke the tool more than once, so one `/ask` can accumulate multiple attempts.

**Instrumentation:**

- Reused the existing `AIRLINE_ATTEMPTS` histogram (`airline_attempts_per_request`) and `AIRLINE_RETRIES` counter (`airline_retries_total{reason}`).
- The attempt total is now recorded once per request in the outer `finally` (`tools/airline_api.py:1508-1509`), for success and failure. The previous success-only observation was removed to avoid double counting.
- Cache hits and requests that fail before any attempt record no observation. The 429/402 quota probe to `serpapi.com/account.json` is excluded because it is not a flight-search attempt.
- No query text, booking token, traveler ID or other user data is used as a metric label. Local label check: `airline_attempts_per_request` exposes only the histogram bucket label `le`; `airline_retries` exposes only `reason`.

**Counting-fake proof (zero network calls):**

`tests/test_airline_api.py` adds `_CountingClient` and three tests. The metric delta is `REGISTRY.get_sample_value("airline_attempts_per_request_sum")` after minus before, compared with the fake's observed search calls. The existing degraded-network retry-budget test now also asserts the metric delta equals 2 after two failed outbound attempts.

| Case | Metric delta | Fake search calls | Retry delta |
|---|---|---|---|
| Ordinary lookup | 1 | 1 | 0 |
| One 503 retry, then success | 2 | 2 | `http_5xx` +1 |
| Second identical `use_cache=True` call | 0 | 0 new (1 on first call) | 0 |

| Command | Result |
|---|---|
| `venv/bin/python -m pytest tests/test_airline_api.py -q -k "airline_attempt_metric"` | **3 passed** |
| `venv/bin/python -m pytest tests/test_airline_api.py -q -k "airline_attempt_metric or honors_total_attempt_budget"` | **4 passed** (adds the failed-attempt case) |
| `venv/bin/python -m pytest tests/test_airline_api.py tests_slow/test_observability_metrics.py -q` | **33 passed** |

**Interpretation:** these are outbound attempts, not billed searches. Provider billing remains unverified; an invoice may treat cache hits, retries, failed requests or quota probes differently. Handoff metering, watch polling and spending caps are untouched.

### Order 5 selected-flight and watch metering, 2026-12-10

The selected-flight path is `POST /booking/handoff/resolve` → `booking_resolve_handoff` → `_resolve_handoff_detail_coalesced` → `build_booking_handoff_url` → `resolve_booking_token_with_details` → `_fetch_booking_options_payload` → SerpAPI booking-options HTTP GET. The frontend opens an already-ready provider link without calling the resolve route. The API rejects an unauthenticated guest before reaching the resolver. Cached booking payloads exit before the outbound call.

Added `booking_options_outbound_attempts_total` without labels. It increments immediately before each outbound booking-options GET, including retries and failed HTTP calls. `airline_attempts_per_request_sum` counts outbound flight-search attempts separately. The health check also calls the SerpAPI search endpoint, so `airline_health_outbound_attempts_total` now counts those probes separately. For local reconciliation, add the deltas of all three metrics and compare them with observed SerpAPI search calls. These are attempt counts, not proof of provider billing. A process restart resets Prometheus counters, so invoice reconciliation will need persistent usage records or retained scrape data.

| Local case | Search attempts | Booking-options attempts | Fake outbound calls |
|---|---:|---:|---:|
| One selected booking lookup | 0 | 1 | 1 |
| One booking lookup with a 503 retry | 0 | 2 | 2 |
| Cached booking payload | 0 | 0 | 0 |
| One watch poll reading a cached fare | 0 | 0 | 0 |

A health probe contributes one additional attempt to `airline_health_outbound_attempts_total` when it reaches SerpAPI. The account-status probe uses `/account.json` and is outside the search-endpoint attempt total.

`trip_result_outcomes_total{outcome}` records `useful`, `empty` or `error` once for each fresh, completed `/ask` response in either stream mode. A useful result contains at least one displayed flight and no terminal error or no-flights reason. It accepts the planner's Pydantic result and plain dictionaries. The fixed outcome labels exclude travel details and user identity. Duplicate requests rejected by admission and incomplete requests without a final response belong to separate admission/stream metrics. This is an API completion count. It does not measure whether the browser rendered the card or whether a traveler opened a provider.

The existing pilot auth tests cover a guest denial before resolver execution. The browser tests cover an already-ready link with zero resolve calls. The counting fake in `tests/test_booking_handoff.py` covers actual outbound booking-options calls. The watch test in `tests/test_price_tracker.py` verifies a valid held row reads cached route/date fare data and leaves both attempt metrics unchanged. The watch currently checks prices captured by other searches. It has no scheduled provider refresh, so a paid watch cannot promise fresh fare observations yet.

| Command | Result |
|---|---|
| `venv/bin/python -m pytest -q tests/test_api.py::test_ask_sync_contract_includes_non_null_all_flights tests/test_api.py::test_ask_non_stream_warning_fallback_is_not_success tests/test_api.py::test_ask_non_stream_error_preserves_handoff_contract_fields tests_slow/test_streaming.py tests/test_booking_handoff.py tests/test_pilot_handoff_auth.py tests/test_price_tracker.py tests/test_airline_api.py tests_slow/test_observability_metrics.py` | **60 passed**. One installed FastAPI/Starlette deprecation warning. |
| `git diff --check` | Passed. |

Next, order 6 needs an owner-configured pilot spending ceiling and a persisted, atomic allowance at outbound provider call sites. These local counters alone cannot enforce a monthly budget. An invoice comparison still requires the provider's billed usage for the same time window.

### Order 6 pilot-wide monthly allowance, 2026-12-10

The note above is superseded by this implementation record.

**Limit configuration.** The server reads `PILOT_SERPAPI_MONTHLY_ATTEMPT_LIMIT`. Unset or blank preserves the previous local behavior with no cap. A non-negative integer caps all outbound flight-search, booking-lookup and health-probe attempts across the pilot. Invalid or negative values fail closed with a limit of 0. No ceiling is committed in the repository: production release remains gated on an owner-approved value.

**Persisted atomic counter.** `pilot_provider_allowance` has one row per UTC month (`month` primary key, `attempts_used`, `updated_at`). `reserve_pilot_attempt` opens one transaction and runs `INSERT ... ON CONFLICT (month) DO NOTHING`, then `UPDATE ... WHERE month = :month AND attempts_used < :limit`. The update's rowcount is the reservation result. SQLite gets `PRAGMA busy_timeout=30000`. The same statements are compatible with PostgreSQL.

**Enforcement points.**
- `tools/airline_api.py` `search_flights`: `reserve_pilot_attempt_async("flight_search")` immediately before every `client.get` in the retry loop. Every retry reserves again.
- `tools/booking_handoff.py` `_fetch_booking_options_payload`: `reserve_pilot_attempt_async("booking_lookup")` immediately before every booking-options GET. Every retry reserves again.
- `tools/airline_api.py` `health_check`: `reserve_pilot_attempt_async("health_probe")` before the health search GET. A denial returns `"degraded"` without an HTTP call.
- The 429/402 `/account.json` quota probe is not counted as a flight-search attempt, matching the order 5 meter.

**Clear API errors.** `/ask` non-stream returns `429` with `error=pilot_provider_allowance_exceeded`, `allowance` metadata (`month`, `limit`, `attempts_used`, `reset_at`) and `Retry-After`. `/ask?stream=true` emits `[ERROR]` plus a `[DONE_JSON]` payload with `failure_reason=pilot_provider_allowance_exceeded` and the same metadata. `/booking/handoff/resolve` returns `429` with the same detail payload and `Retry-After`. `/health` reflects `degraded`. The planner and handoff resolver re-raise the exception through their broad fallbacks instead of turning it into a generic provider failure.

**Metric and log hygiene.** `pilot_allowance_events_total{operation,outcome}` uses fixed operation/outcome labels only. The denial warning logs `operation`, `month`, `limit` and `attempts_used`. No query text, bearer token, booking token or traveler ID is added.

**Counting-fake checks (zero external calls).**

| Command | Result |
|---|---|
| `venv/bin/python -m pytest tests/test_pilot_allowance.py -q` | **4 passed.** Unset limit preserves behavior; limit 2 denies the third; 10 concurrent reservations allow exactly 2 and persist 2; restart with a fresh engine on the same SQLite file denies the third. |
| `venv/bin/python -m pytest tests/test_airline_api.py -q -k "pilot_allowance"` | **3 passed.** Third ordinary search makes 0 HTTP calls; a 503 retry consumes 2 and the next search makes 0; third health probe returns `degraded` with 0 HTTP calls. |
| `venv/bin/python -m pytest tests/test_booking_handoff.py -q -k "pilot_allowance"` | **2 passed.** Third booking fetch makes 0 HTTP calls; the real handoff resolver propagates the allowance exception. |
| `venv/bin/python -m pytest tests/test_pilot_handoff_auth.py -q` | **3 passed.** Guest denial, invited handoff, and booking-route `429` with allowance metadata. |
| `venv/bin/python -m pytest tests/test_api.py -q -k "pilot_allowance"` | **1 passed.** `/ask` returns `429` with `pilot_provider_allowance_exceeded` and allowance metadata. |
| `venv/bin/python -m pytest tests/test_pilot_allowance.py tests/test_airline_api.py tests/test_booking_handoff.py tests/test_pilot_handoff_auth.py tests/test_api.py -q` | **109 passed.** One installed FastAPI/Starlette deprecation warning. |

**Files:** `core/pilot_allowance.py` (new), `agents/database.py`, `core/metrics.py`, `tools/airline_api.py`, `tools/booking_handoff.py`, `agents/planner_agent.py`, `api/app.py`, `api/services_booking_tracking.py`, `.env.example`, `docs/environment-secrets-contract.md`, `tests/conftest.py`, `tests/test_pilot_allowance.py`, `tests/test_airline_api.py`, `tests/test_booking_handoff.py`, `tests/test_pilot_handoff_auth.py`, `tests/test_api.py`.

**Remaining gaps:** local race/restart proof uses file-backed SQLite; a PostgreSQL-backed concurrency run is still needed in CI/staging. Per-user allowances, watch expiry and scheduled watch polling remain the next slice. Provider billing and invoice reconciliation remain unverified. The limit is unset locally; production release is gated on an owner-approved value.

### Order 6 invited-traveler allowance integration, 2026-12-10

Invited principals from `AUTH_BEARER_TOKENS` are propagated through `/ask` stream and non-stream planner execution and `/booking/handoff/resolve` using a scoped request context. Guest requests retain pilot-wide-only accounting. The traveler counter is persisted by `(principal_id, UTC month)` and reserved atomically in the same transaction as the pilot-wide row; rejection of either counter rolls back both. Raw bearer tokens, IPs and principal IDs are not metric labels.

`PILOT_TRAVELER_MONTHLY_ATTEMPT_LIMIT` configures the invited-traveler limit. The three outbound call sites use the combined reservation: flight search, booking-options lookup and health probe. Pilot denial preserves `PilotAllowanceExceeded` 429/SSE semantics; traveler denial returns `429` with `traveler_provider_allowance_exceeded`, `reset_at`, `Retry-After` and usage metadata. Guests/unset traveler limit delegate to the existing pilot reservation.

| Command | Result |
|---|---|
| `venv/bin/python -m pytest tests/test_traveler_allowance.py tests/test_pilot_allowance.py tests/test_pilot_handoff_auth.py tests/test_airline_api.py tests/test_booking_handoff.py tests/test_api.py -q` | **117 passed** after integration; no provider calls in allowance fixtures. |
| `git diff --check` | Passed. |

The integrated tests cover real reservation under the authenticated API context for non-stream and stream search and for selected-flight handoff. File-backed SQLite fixtures cover concurrency and fresh-engine restart. PostgreSQL concurrency still needs a CI or staging run. Watch expiry and scheduled fare refresh remain open before any paid-watch trial. Provider billing, live handoff and deployment remain unverified.

### Order 7 packaging review, 2026-12-10

**Source revision.** Base `f6f8c34` (`dev`) plus the uncommitted order 1–6 work, including the concurrent invited-traveler allowance integration. The main worktree was left untouched. An isolated `git worktree` was created at `f6f8c34`, overlaid with the current working tree, and committed as snapshot **`8effc8ee4f503965eb37cbfcf363ecda11d11068`**. The API image and UI artifact were built from that snapshot; the snapshot includes `core/traveler_allowance.py`, its tests and the `traveler_provider_allowance` table.

**Lock verification.**
- `requirements.lock` was stale: it did not include the runtime `langgraph`/`structlog` inputs. Regenerated with `venv/bin/pip-compile --output-file=requirements.lock requirements.txt`. Key pins now include `langgraph==1.3.1`, `langgraph-checkpoint-postgres==3.2.1`, `structlog==26.1.0`, `pydantic==2.13.4` and `fastapi==0.135.3`.
- The runtime image imports `langgraph`, `structlog`, `fastapi` and `sqlalchemy` successfully.
- `Dockerfile` now installs `requirements.lock` and adds a `node:22-slim` frontend-builder stage that runs `npm ci --include=dev` and `npm run build`, then copies `frontend-levasion/dist` into the runtime image.
- `frontend-levasion/package-lock.json` (lockfileVersion 3, 230 packages) was verified with `npm ci --include=dev`. The first local attempt omitted dev dependencies because the shell had `NODE_ENV=production`, leaving `tsc` unavailable. The final command and the Dockerfile include dev dependencies explicitly.

**Build commands.**
- `npm ci --include=dev --no-audit --no-fund`
- `npm run build` (in `frontend-levasion`)
- `docker build --progress=plain -t levasion-pilot:order7-8effc8ee4f50 .` (from the snapshot)

**Artifacts.**
- Snapshot revision: `8effc8ee4f503965eb37cbfcf363ecda11d11068`
- API image ID: `sha256:e6f2dbc3ffebe0ebb430f1d82026ca7718ff7ad37f0944f3b8029a869cd17daf`
- API image archive SHA-256 (`docker save`): `b1bbd64ccfae937f61e2bff49e17738efeb314660e9db019f32a8588937b6dca`
- Production UI tarball SHA-256 (`ui-dist.tar.gz`): `3a7a09391fe2a7257e5118b7a24f0f1f3d3d291c5866153a6744db2bbcde23f9`
- UI content manifest SHA-256: `a54afe09ee859a6ddaf33856b7cf0a5a63e369a339c81a7023ca96f93bf05cc6`
- `/app/frontend-levasion/dist` in the image matches the host UI artifact exactly (`diff -r` clean; identical manifest).

**Checks.**

| Check | Result |
|---|---|
| API container starts | `Application startup complete`; `Uvicorn running on http://0.0.0.0:8000` |
| `GET /health/live` | `200 {"status":"alive"}` |
| `GET /health` | `200`; body reports degraded key_manager/Ollama because the isolated test env has no provider keys or Ollama. Not a packaging failure. |
| Runtime imports in image | `python -c "import langgraph, structlog, fastapi, sqlalchemy"` succeeded |
| Production UI route | `http://127.0.0.1:4175/planner` → `200`, heading `Planner`, title `frontend-levasion`, loaded in Chromium |
| Image sentinel scan | `ORDER7_SENTINEL_DO_NOT_SHIP_9c4f` absent from `/app` and `/usr/local` |
| Image env files | No `.env*` files under `/app` |
| Image generated data | No `__pycache__`, `*.pyc`, `node_modules`, `test_venv`, `.git`, `local.db`, Playwright reports/results |
| Docker context | `.env`, `frontend-levasion/.env.local`, `frontend/.env.local` excluded; `package-lock.json` included |
| UI sentinel scan | Sentinel absent from `dist` |
| Docker build | Exit 0; image export completed |
| `git diff --check` | Passed |

**Provider posture.** The API ran with `TESTING=1`, `PLANNER_PREWARM=0`, `LLM_MODE=ollama_only` and `USE_CLOUD_LLM=0`. No provider credentials were supplied and no `/ask` or provider calls were made. The UI route load makes no API call.

**Failures fixed during packaging.** Stale Python lock missing LangGraph/structlog; `npm ci` omitting dev dependencies under `NODE_ENV=production`. Both are fixed and the final build/checks pass.

**Remaining gaps.** The image is local only: no registry digest or push. CI promotion, deployment, Caddy/ingress, and paid-watch polling remain later orders. The image is large (~999 MiB); no size optimization was attempted. Production release still depends on an owner-approved provider attempt limit.

### Step 3 / order 8 CI release gate, 2026-12-10

**Gate changes in `.github/workflows/ci.yml`.**
- Replaced the old `e2e-tests` job with `frontend-levasion`. It installs `requirements.lock` plus `requirements-dev.txt`, uses Node 22, runs `npm ci --include=dev`, `npm run lint`, `npm run build`, uploads `frontend-levasion/dist`, installs Playwright browsers, runs `npx playwright test`, then runs the pilot/traveler allowance tests and the three route-level allowance groups.
- `auto-merge.needs` now includes `frontend-levasion` and `image-scan`.
- `image-build.needs` includes `frontend-levasion` and the backend/audit jobs. It checks out `github.sha`, builds/pushes `staging-${github.sha}`, and exposes the `docker/build-push-action` digest.
- `image-scan` scans `image@${digest}` with Trivy `exit-code: 1`, CRITICAL/HIGH, `ignore-unfixed`, and uploads the report.
- `promote` needs `image-build`, `image-scan` and `auto-merge`; it tags `latest` from the same digest with `docker buildx imagetools create` and uses `environment: production` as the manual approval boundary. It does not rebuild.
- `auto-merge` now verifies `origin/main` is an ancestor of `origin/dev` before merging. The old `docker-build-and-push` job that pushed `latest` before scanning is gone.

**Local gate evidence.**

| Command | Result |
|---|---|
| `npm run lint` (frontend-levasion) | Exit 0 |
| `npm run build` (frontend-levasion) | Exit 0; 1796 modules; `dist/` emitted |
| `npx playwright test --reporter=line` | **8 passed** (7.9s) |
| `venv/bin/python -m pytest -q tests/test_pilot_allowance.py tests/test_traveler_allowance.py tests/test_pilot_handoff_auth.py` | **15 passed** |
| `venv/bin/python -m pytest -q tests/test_airline_api.py -k "pilot_allowance"` | **3 passed** |
| `venv/bin/python -m pytest -q tests/test_booking_handoff.py -k "pilot_allowance"` | **2 passed** |
| `venv/bin/python -m pytest -q tests/test_api.py -k "pilot_allowance"` | **1 passed** |
| Local YAML/gate-graph validation | `GATE_GRAPH_OK`; frontend job in `auto-merge.needs` and `image-build.needs`; scan/promotion reference the digest |

**Failing journey blocks the gate.** A temporary copy of `pilot-auth.spec.ts` with the expected provider href changed to `https://book.example.test/wrong-flight` exited **1** (`Expected wrong-flight`, `Received https://book.example.test/sa-204`). The temporary file was removed, and the real `pilot-auth.spec.ts` exited **0** (1 passed). Because `frontend-levasion` is in `auto-merge.needs` and `image-build.needs`, a non-zero Playwright step fails that job and skips auto-merge, image build, scan and promotion.

**Image digest trace.** The order 7 image ID is `sha256:e6f2dbc3ffebe0ebb430f1d82026ca7718ff7ad37f0944f3b8029a869cd17daf`. Tagging it as a promoted tag preserved the same ID (`DIGEST_PRESERVED=YES`). The workflow uses `staging-${{ github.sha }}` → `steps.build.outputs.digest` → Trivy `image@digest` → `imagetools create --tag latest image@digest`; the promotion job does not rebuild.

**Security scan result.** Local Trivy on the same image (CRITICAL,HIGH, ignore-unfixed) reported **3 CRITICAL / 60 HIGH** across three targets: 9 HIGH, 1 CRITICAL + 1 HIGH, and 2 CRITICAL + 50 HIGH. Running with the CI gate setting (`exit-code 1`) returned **TRIVY_GATE_EXIT=1**. The scan gate blocks the current image; the promotion path is wired but is not reached for this image. This is a release blocker to fix (base/packages) or to resolve with an owner-approved policy decision.

**Fresh current-source local artifact check, 2026-12-10.** Immediately before the final build, the current worktree snapshot fingerprint (tracked diff plus sorted untracked-file manifest) was `915341847d88285501b65eae554be13ec7e463f619fc351795664d3769a8f914` (24 untracked files). The final image `levasion-pilot:final-local` built successfully with ID `sha256:a000cbd03cb27218126ab46ff6ad997b3f6ce4d72f7d7d62f5798fcd951acad2`, size 1,054,324,568 bytes (`docker inspect`). This evidence note was updated after the build, so the fingerprint describes the build inputs, not the later documentation text. Synthetic production Compose validation exited 0. Focused restore/reconciliation tests passed **6/6** after the build. The cached Trivy image was invoked with the exact CI gate (`docker run ... aquasec/trivy:latest image --ignore-unfixed --severity CRITICAL,HIGH --exit-code 1 ...`) but could not download its vulnerability DB: DNS timeout resolving `mirror.gcr.io`; therefore no fresh vulnerability count is claimed and the prior 3 CRITICAL/60 HIGH result remains the last usable scan evidence. A non-printing source/image secret-pattern check found one expected placeholder-only `.env.example` source match and zero image matches. Lightweight package inventory hashes were recorded (`dpkg` `546bc2751fe0c8e5b24b888422a155e5c1b72084eb2deeb4cda133d5700da934`; Python `pip freeze` `59fa1b96f7935e58712072c24f6fb9f201288ec1687d9876bd66e311b6e5a50b`); this is not a standards-compliant SBOM, and Syft was unavailable. **Corrected 2026-12-11:** SBOM generation is no longer an unwired gap — `.github/workflows/ci.yml` now has an `image-sbom` job (CycloneDX JSON for the same tested digest as the scan, required by `promote`). See “Order 8–10 migration, backup and release-gate reconciliation, 2026-12-11”. The sentence above records the 2026-12-10 local state only.

**Auto-merge review and release effect.** Before this change, the dev-to-main auto-merge ran on a dev push after the listed jobs, merged `origin/dev --no-ff` into main and pushed. It did not wait for frontend lint/build/Playwright/pilot tests, did not verify main ancestry, and included `zap-baseline` (`continue-on-error`) and `ragas-eval` (mock). The main push triggered a second CI run; `docker-build-and-push` checked out main, pushed `latest` and `${github.sha}` before Trivy scanned `latest`. A scan failure could not unpublish the already-pushed image, and the image SHA was the merge commit rather than the tested dev SHA. Locally, `git merge-base --is-ancestor main dev` returns 0 and `dev..main` is empty, so the merge tree equals dev; the old flow’s content matched dev but did not record one tested digest. After this change, the frontend/pilot tests and the digest scan gate auto-merge; the ancestor guard prevents a merge when main has commits not in dev; the image is built from the tested dev `github.sha`, scanned by digest and promoted from that same digest after auto-merge. The main push only reruns tests. The `production` environment must be configured with required reviewers in GitHub; that is an owner-side setting, not repository state.

**Remaining gaps.** Branch protection/required checks and production environment reviewers still need GitHub-side configuration. No push, merge, deployment or remote CI run was performed. The earlier order 7 image failed Trivy; the final local image has no completed scan because the vulnerability database download timed out. Promotion remains blocked pending a fresh passing scan. The gate inputs are uncommitted and must be committed before the gate can run remotely: `.github/workflows/ci.yml`, `frontend-levasion/src/components/FlightResults.tsx`, `frontend-levasion/tests/e2e/pilot-auth.spec.ts`, `tests/pilot_server.py`, `tests/test_pilot_allowance.py`, `tests/test_pilot_handoff_auth.py`, and `tests/test_traveler_allowance.py`. `zap-baseline` remains advisory and `ragas-eval` remains a mock. **Corrected 2026-12-11:** this “not yet wired” statement is superseded. `.github/workflows/ci.yml` now has a blocking `secret-scan` job (gitleaks over the commits introduced by the push, `--exit-code 1`, redacted output) in `image-build.needs` and `auto-merge.needs`, and an `image-sbom` job (CycloneDX JSON via `anchore/sbom-action` for the same `image@digest` that `image-scan` scans) in `auto-merge.needs` and `promote.needs`. The gates are wired; their success on a release still depends on the items in the 2026-12-11 section below — branch protection/required checks, production environment reviewers, registry secrets and a fresh passing image scan. No remote CI run or passing scan is claimed here; see the current release packet/evidence.

### Step 4 / order 9 topology and recovery drill, 2026-12-10

**Compose and Caddy corrections.**
- `docker-compose.yml`: PostgreSQL healthcheck and `service_healthy` dependency; API `env_file` uses `${API_ENV_FILE:-.env}`; `ENFORCE_SECRET_ENV_VALIDATION` is configurable; the hardcoded Ollama host was removed; database and monitoring ports are `expose`-only.
- `deploy/compose.prod.yml`: Caddy mounts `${FRONTEND_DIST_DIR}` at `/srv` and proxies to `api:8000`; API uses `${API_IMAGE}` and resets the base build/host ports; API, PostgreSQL, Prometheus and Grafana have no published host ports; a `${BACKUP_DIR}` volume is mounted for dumps; the public Grafana site/env was removed.
- `deploy/Caddyfile`: static SPA fallback `try_files {path} /index.html`; an API matcher routes `/ask*`, `/booking/*`, `/health*`, `/alerts/*`, `/jobs/*`, `/plan/*`, `/v1/*`, `/v2/*`, `/version`, `/metrics`, `/llm/*`, `/docs*` and `/debug/*` to `api:8000`; `flush_interval -1` and a 300s read timeout for streaming; the Grafana site block is gone.
- `monitoring/prometheus.yml`: scrape target is now `api:8765` (the API's internal metrics server), not `api:9091`.
- `deploy/backup/pg_restore_test.sh`: requires the backup-bound `.manifest` emitted by `pg_backup.sh`, verifies its dump SHA-256, compares restored tables/counts only against that immutable archive snapshot, fails on missing tables and row-count mismatches, and refuses to drop an existing scratch DB unless `DROP_EXISTING_SCRATCH_DB=1` is explicitly set. A newly-created scratch DB is cleaned up by default (`KEEP_SCRATCH_DB=1` retains it). `pg_backup.sh` checks placeholders and builds the manifest by restoring the archive into an isolated temporary database.

**Local evidence (synthetic, no provider calls).**

| Check | Result |
|---|---|
| Resolved Compose ports (isolated project `levasion-step4`) | Only Caddy publishes `18080`. API `8000/8765`, PostgreSQL `5432`, Prometheus `9090` and Grafana `3000` have `published=[]`; only `expose` entries. |
| API start through Caddy | `GET /health/live` → `200 {"status":"alive"}`; `GET /health` → `200` with `database: ok` (key_manager degraded and Ollama unavailable in the keyless test env). |
| Direct page refresh | `GET /planner` → `200 text/html`; Chromium loaded `/planner` with heading `Planner` and title `frontend-levasion`. |
| `/ask` streaming through Caddy | `POST /ask?stream=true` → `200 text/event-stream`, `Transfer-Encoding: chunked`, `X-Accel-Buffering: no`; first byte 6.6 ms, total 37.6 ms; events `reasoning_step`, `[ERROR]`, `[DONE_JSON]`, `done`. No provider key was configured, so the expected no-key error streamed; no external call. |
| Historical PostgreSQL backup (superseded) | The earlier `pilot_restore_marker` drill compared live-source counts and predates the backup-bound manifest; it is not evidence for the current script. |
| Fresh disposable PostgreSQL drill | Disposable `postgres:16` container, synthetic `restore_drill_marker=local-manifest-drill`; `pg_backup.sh` emitted dump + SHA-256 + `.manifest`; `pg_restore_test.sh` exited 0 with marker and `restore_drill_marker scratch=1 snapshot=1`; pre-existing `restore_scratch` exited 3 without dropping it. Container was removed after the drill. |
| Restore script fixtures | `venv/bin/python -m pytest -q tests/test_pg_restore_test.py tests/test_reconcile_provider_usage.py` → **6 passed** (existing scratch refusal, bad restored fixture, paired metric window, provider mismatch, total and per-series counter resets); `bash -n deploy/backup/pg_backup.sh deploy/backup/pg_restore_test.sh` → exit 0. |
| Application rollback | Candidate image `sha256:a8c09b2f6e50c03951d8890e0418dabfd020d9e9ee73171c878e833caa42f59b`; prior image `sha256:e6f2dbc3ffebe0ebb430f1d82026ca7718ff7ad37f0944f3b8029a869cd17daf`. Recreated the API with `API_IMAGE=levasion-pilot:order7-prior` and restarted Caddy; container image ID equals the prior digest; `/health/live` → `200 {"status":"alive"}`. |
| Cleanup | `docker compose ... down -v`; no `levasion-step4` containers; host port `18080` free. |

**Exact staging configuration.**
- Host: owner-approved single Linux VM with Docker Compose v2, DNS for `TRAVEL_DOMAIN`, inbound 80/443, restricted SSH, persistent PostgreSQL/Caddy volumes and an off-host backup destination. This host is missing.
- Command: `docker compose -f docker-compose.yml -f deploy/compose.prod.yml up -d`.
- Required environment:
  ```
  TRAVEL_DOMAIN=https://<owner-domain>
  TLS_ACME_EMAIL=<ops-email>
  API_IMAGE=<registry>/llm-travel-agent@sha256:<tested-digest>
  API_ENV_FILE=/etc/levasion/api.env
  FRONTEND_DIST_DIR=/srv/levasion/frontend-levasion-dist
  BACKUP_DIR=/srv/levasion/backups
  POSTGRES_PASSWORD_FILE=/etc/levasion/secrets/postgres_password
  GRAFANA_ADMIN_USER_FILE=/etc/levasion/secrets/grafana_admin_user
  GRAFANA_ADMIN_PASSWORD_FILE=/etc/levasion/secrets/grafana_admin_password
  DATABASE_URL=postgresql://llm_user:<password>@postgres:5432/llm_travel
  ```
- Server-side `api.env`: `DATABASE_URL`, `ADMIN_TOKEN`, `AUTH_BEARER_TOKENS` (pilot invites), `SERPAPI_KEY_n` (quota-approved), `PILOT_SERPAPI_MONTHLY_ATTEMPT_LIMIT`, `PILOT_TRAVELER_MONTHLY_ATTEMPT_LIMIT`, Ollama/cloud LLM settings and `ENFORCE_SECRET_ENV_VALIDATION=1`.
- Monitoring: no public Grafana route. Use an SSH tunnel to `prometheus:9090`/`grafana:3000` or an operator-only admin path. Prometheus scrapes `api:8765`; the API metrics server started in the local run.
- UI artifact: copy the tested `frontend-levasion/dist` to `FRONTEND_DIST_DIR`; API image and UI artifact must come from the same tested revision.
- Backup drill (corrected 2026-12-11): PostgreSQL is private, so run the Compose wrappers instead of the host-client scripts:
    ```bash
    export COMPOSE_ENV_FILE=/home/llm-agent/compose.env
    export BACKUP_DIR=/srv/levasion/backups
    deploy/backup/compose_pg_backup.sh
    DUMP=$(ls -1t "$BACKUP_DIR"/pg_backup_*.dump | head -1)
    SCRATCH_DB=llm_travel_restore_test EXPECTED_MARKER_TABLE=<marker_table> \
      EXPECTED_MARKER_COLUMN=value EXPECTED_MARKER_VALUE=<value> \
      deploy/backup/compose_pg_restore_test.sh "$DUMP"
    ```
    Both wrappers run `pg_dump`/`pg_restore` inside the `postgres` service. Copy the `.dump`, `.sha256` and `.manifest` off-host together. `deploy/backup/pg_backup.sh` and `pg_restore_test.sh` are the legacy host-client scripts and cannot reach the private Compose database — `docs/persistence-backups.md` is the canonical contract.

**Specific staging dependencies (blocking the live check).**
- Owner-approved host, domain/DNS, TLS email and SSH access; no host was supplied.
- Docker registry credentials plus the tested image digest pushed; only local image IDs are available.
- Staging secrets: PostgreSQL password, `ADMIN_TOKEN`, pilot invite tokens, provider keys (`SERPAPI_KEY_n`), Grafana secrets and LLM credentials/Ollama endpoint.
- Owner-approved provider quota and monthly spending ceiling (`PILOT_SERPAPI_MONTHLY_ATTEMPT_LIMIT`); the live `/ask` provider landing requires this. The local `/ask` returned the expected no-key error with zero external calls.
- Owner approval to run the live staging check. It has not been performed.

**Remaining gaps.** The local Caddy logs showed non-blocking `header_up X-Forwarded-*` redundancy warnings; functionality passed. No push, merge or deployment was performed. The order 7 image remains blocked by the Trivy findings recorded above.

### Pilot analytics instrumentation, 2026-12-10

- Added `pilot_analytics_daily(event_day, event_name, count)` and public `POST /analytics/event`. The request model accepts only `visit`, `search_submitted`, `useful_result` or `provider_open` and forbids extra fields. A `visit` on a later UTC day than the anonymous last-visit date cookie records `return_visit`; the cookie holds only the date, never a visitor ID or bearer token.
- Frontend `recordPilotEvent` sends only `{event}` with `credentials: include`, `keepalive`, and no Authorization header. Wired `visit` on App load, `search_submitted` on Planner submit, `useful_result` when flight results render, and `provider_open` on the selected provider link. Caddy routes `/analytics/*` to `api:8000`.
- Checks: `venv/bin/python -m pytest -q tests/test_pilot_analytics.py` → **3 passed**. Broader backend suite (`test_pilot_analytics.py`, `test_api.py`, `test_pilot_allowance.py`, `test_traveler_allowance.py`, `test_pilot_handoff_auth.py`, `test_airline_api.py`, `test_booking_handoff.py`) → **120 passed**. Frontend `npm run lint` and `npm run build` → pass. `npx playwright test tests/e2e/pilot-analytics.spec.ts` → **1 passed**; full Playwright suite → **9 passed**. The browser fixture asserts exactly one each of `visit`, `search_submitted`, `useful_result` and `provider_open`, bodies with only `event`, and no Authorization header, query text or booking URL.
- Provider reconciliation: `scripts/reconcile_provider_usage.py` now requires paired Prometheus snapshots (`--metrics-start`/`--metrics-end`) and an ordered provider `window_start`/`window_end`; it computes the counter delta, rejects resets and non-integer values, and never compares one cumulative snapshot directly to a period total. Synthetic fixtures report `metric_attempts=3 provider_search_endpoint_calls=3 delta=0` → exit 0; the mismatched report reports `delta=-1` → exit 1; the reset fixture exits 2. The real provider usage report is owner-provided.
- Analytics limitation: `/analytics/event` accepts only the four fixed event names and stores anonymous daily aggregates, but a public client can replay valid events. Counts are directional local evidence, not tamper-resistant billing or cohort data; staging should add rate limiting or trusted server-side event emission before decisions based on absolute counts.
- Pilot plan: measurement definitions, pilot cost ledger, invitation draft, feedback questions and readiness/dependencies are in `ROADMAP-TO-FIRST-USERS.md` under “Small free-user pilot: prepared plan.” No invitations were sent; no actual traveler results exist. The live staging check remains blocked on the owner-approved host, credentials and provider quota recorded above.
- Remaining: commit the new analytics files and browser fixture; obtain the real provider usage report for the pilot window; complete staging readiness before invitations.

### Order 8–10 migration, backup and release-gate reconciliation, 2026-12-11

**Scope and boundary.** Reviewed `docs/LUNA-EXECUTION.md`, `deploy/README-deploy.md`, `deploy/DEPLOY-RUNBOOK.md`, `docs/persistence-backups.md`, `docs/deployment-topology.md`, `deploy/backup/compose_pg_backup.sh`, `deploy/backup/compose_pg_restore_test.sh` and `tests/test_pg_restore_test.py`; read-only review of `core/pilot_schema_migrations.py`, `agents/database.py:254` (`init_db`), `api/app.py:1290` (startup), `docs/PILOT-SCHEMA-UPGRADE.md` and `.github/workflows/ci.yml`. No live data or pre-existing database/volume was touched. Every drill ran in a disposable Compose project (`levasion-agent4`) with synthetic tables, then the project, its containers and its volume were removed.

**Corrected migration path.** The operator steps above now match the code.

- Startup (`api/app.py` → `agents.database.init_db()`) runs `Base.metadata.create_all()` plus two fixed `ADD COLUMN` helpers. It creates **missing tables** and adds that listed set of columns, and is idempotent; it does not alter an existing table (no type change, constraint, index, drop, backfill or nullability change).
- `core/pilot_schema_migrations.py` is **not** imported by startup. It is an explicit operator command: `docker compose ... exec -T api python -m core.pilot_schema_migrations --confirm-pilot-migration`. It is versioned (`pilot_schema_migrations`), transactional, idempotent at the current version, fail-closed on unknown tables or an unrecognised legacy shape, bounded by `lock_timeout=5s`/`statement_timeout=60s`, and requires `--confirm-pilot-migration` (otherwise exit 2).
- Rule recorded in `docs/persistence-backups.md`: a backup is taken **before** any schema-affecting deploy, then the tested image is deployed, then the migration is run only when the release notes require it, then smoke checks.
- Rollback: revert `API_IMAGE` to the prior tested digest (`docker compose ... up -d api`, one container recreated, database untouched), verify `/health/live`, `/health` and a public page, and record `rollback_elapsed_seconds` measured from the first disruptive command to the first 200 from the public health check. A schema-breaking rollback restores the pre-deploy dump and the prior image together; the pilot migration has no down revision.

**Corrected backup/restore path.** `deploy/backup/compose_pg_backup.sh` is canonical: `pg_dump`/`pg_restore`/`psql` run inside the private `postgres` service, so the host needs no client tools and no database port. `deploy/backup/pg_backup.sh` and `pg_restore_test.sh` are now labelled legacy/non-Compose in `deploy/DEPLOY-RUNBOOK.md` (active checklist step 7 replaces the archived step 14), `deploy/README-deploy.md`, `docs/persistence-backups.md` and the topology exit checklist.

**Defects fixed in the untracked Compose wrappers.**

1. `docker compose exec -T` attaches stdin, so the `psql` call inside the per-table `while read` loop consumed the loop's own input: a two-table fixture produced a manifest with **only the first table** (`tables_recorded=1`, `restore_drill_marker` missing). Both wrappers now define `compose_exec` with `< /dev/null` for every call that takes no piped input; the same fixture now records both tables.
2. Neither wrapper accepted `COMPOSE_FILE`/`COMPOSE_PROJECT_NAME`, so they could not target an isolated drill project; both now build the Compose arguments from `COMPOSE_ENV_FILE` + `COMPOSE_FILE` (colon-separated) + optional `--project-name`, matching the canonical command.
3. Missing pre-flight: a non-running `postgres` service, a missing Compose env file, a placeholder/empty `POSTGRES_USER`/`POSTGRES_DB`, a bad `RETAIN_COUNT`, an empty dump and an unreadable archive now abort with a clear message and a non-zero exit before artifacts are created.
4. The restore drill had no `DROP_EXISTING_SCRATCH_DB`/`KEEP_SCRATCH_DB` parity with the host script, did not refuse `SCRATCH_DB` equal to the live `POSTGRES_DB`, and stripped all whitespace from the marker value (a marker containing a space could never match). All three are fixed; the marker comparison now strips only CR/LF and the failure prints a hint when the marker table holds several rows.
5. Table names were interpolated into SQL without validation in the backup manifest step; they are now constrained to `^[A-Za-z_][A-Za-z0-9_]*$`, and the manifest is written last (dumps, checksums and temporary databases are removed on failure).

**Commands and results** (disposable `postgres:16`, project `levasion-agent4`, synthetic data only):

| Command | Result |
|---|---|
| `bash -n deploy/backup/compose_pg_backup.sh deploy/backup/compose_pg_restore_test.sh deploy/backup/pg_backup.sh deploy/backup/pg_restore_test.sh` | exit 0 for all four |
| `COMPOSE_ENV_FILE=… COMPOSE_PROJECT_NAME=levasion-agent4 COMPOSE_FILE=<fixture> BACKUP_DIR=… deploy/backup/compose_pg_backup.sh` | exit 0; `.dump` 4967 B, `.sha256`, `.manifest`; `tables_recorded=2`; manifest `drill_rows=5`, `restore_drill_marker=1`; `sha256sum -c` → `OK` |
| Restore drill with `EXPECTED_MARKER_TABLE/COLUMN/VALUE` | exit 0; `marker_check=PASS`; `drill_rows scratch=5 snapshot=5`; `restore_drill_marker scratch=1 snapshot=1`; `=== Restore test PASSED ===` |
| Documented drill snippet executed verbatim (seed → backup → drill) | exit 0; `marker_check=PASS … value=drill-20261211T060103Z`; `drill_rows scratch=5 snapshot=5`; a 0-row table compared as `scratch=0 snapshot=0` |
| Bad marker value | exit 1, `ERROR: marker mismatch` |
| Tampered dump | exit 1, `ERROR: backup-bound manifest checksum mismatch` |
| Manifest row count forged to 9999 | exit 1, `ERROR: row count mismatch for drill_rows (scratch=5 snapshot=9999)` |
| Pre-existing scratch database | exit 3, refused, and the pre-existing sentinel row survived (`SELECT v FROM sentinel_keep_me` → `42`) |
| `SCRATCH_DB` equal to `POSTGRES_DB` | exit 2, `ERROR: SCRATCH_DB must not be the live database` |
| `DROP_EXISTING_SCRATCH_DB=1` | exit 0, explicit reset only |
| `KEEP_SCRATCH_DB=1` | exit 0, scratch database retained |
| `migrate_pilot_schema` first/second/third run | `2` / `2` / `2`; one `pilot_schema_migrations` row; 9 public tables created (including member profiles and itineraries) |
| `migrate_pilot_schema` with an unknown public table present | refused: `unknown public tables present; refusing migration` |
| `venv/bin/python -m pytest -q tests/test_pg_restore_test.py` | **10 passed** (2 existing host-script cases + 8 new Compose pre-flight cases) |
| `git diff --check` | exit 0 |
| Compose argument order, production files | `docker compose --env-file <file> -f docker-compose.yml -f deploy/compose.prod.yml config --quiet` → exit 0, with and without `--project-name`; only `caddy` shows `published` 80/443 |
| Cleanup | `docker compose … down -v` on the fixture; no `levasion-agent4` container, volume or network remains |

**SBOM and secret-scan reconciliation.** The 2026-12-10 note that “an SBOM artifact and a non-advisory secret scan are not yet wired” is now stale and marked as such above. In `.github/workflows/ci.yml`:

- `secret-scan` runs `zricethezav/gitleaks:v8.24.3` over the commits introduced by the push with `--redact --exit-code 1`, and fails closed when it cannot bound the range; it is a blocking dependency of `image-build` and `auto-merge`.
- `image-sbom` generates a CycloneDX JSON SBOM with `anchore/sbom-action@v0.17.8` for `<image>@<digest>` from `image-build.outputs.digest` — the same digest `image-scan` scans — and uploads the `image-sbom-cyclonedx` artifact (14 days) as a hard failure if missing.
- `promote` requires `image-scan.result == 'success'` **and** `image-sbom.result == 'success'`, then tags `latest` from that same digest without rebuilding, behind `environment: production`.

What remains is owner/GitHub configuration plus a passing run, not repository wiring:

- Branch protection / required status checks on `main` and `dev` (GitHub setting).
- The `production` environment with required reviewers (GitHub setting).
- Repository secrets `DOCKERHUB_USERNAME` and `DOCKERHUB_TOKEN` for build, scan, SBOM and promotion.
- A **fresh passing image scan** for the current image: the gate is wired, but the last recorded local Trivy result was 3 CRITICAL / 60 HIGH, and no post-change remote run exists. No scan is claimed to pass here — see the current release packet/evidence.

**Not verified.** No push, merge, deployment or remote CI run. The composed production stack was rendered but not started from the real env (only the disposable fixture was). The migration drill used a synthetic database, not a copy of any real schema with data. Real provider quota, staging host, TLS and the live `/ask` landing remain owner-dependent, as recorded in the order 9 section.
