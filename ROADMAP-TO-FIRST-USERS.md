# Release and DevOps Roadmap: Current Checkout to First Users

**Project:** L'ÉVASION Travel Planner  
**Revised 2026-12-10.** Launch free flight search for one reachable group, measure whether travelers choose and revisit useful flights, then test whether one optional paid service can cover the whole monthly operating bill.

## From first users to covering the bill

The [Luna execution plan](docs/LUNA-EXECUTION.md) gives each implementation slice a file boundary, an acceptance check and a reviewer handoff.

The July MVP roadmap ends with a public demo. D0–D6 below cover delivery of the pilot. Start talking to travelers during D0. Use their behavior to decide when to widen access and when to try charging. Run the pilot on existing infrastructure or within an owner-selected spending cap. Measure costs at the rate that will apply after promotional credits expire.

| Stage | What to do | Evidence for the next decision |
|---|---|---|
| Choose the first audience, alongside D0–D1 | Try Indian domestic travelers booking around a fixed event time. Recruit through one alumni or professional community Sid already has access to. Ask five people with an upcoming trip to show how they last chose a flight and which options they ruled out. | If several describe the same time-versus-price decision and agree to try the tool on a real trip, use their constraints for the first screen. If their current tool already solves it, change the audience or problem before spending on acquisition. |
| Deliver a free result, D1–D5 | Build Explore → Planner → existing `/ask` → selected provider handoff. Try a request such as “Delhi to Bengaluru, arrive before noon, under ₹8,000.” Show the qualifying options, the fare-check time and why each fits. Say which constraint failed if none qualify. Verify the browser handoff on the selected itinerary. | A traveler can choose an option on their own. Record a failed or unavailable result separately from a useful one. Close the existing credential, frontend contract, recovery and ingress issues before opening access. |
| Learn from a small cohort, D6 | Invite about 20 travelers with upcoming trips through the same community. Ask what they chose, what they checked elsewhere and why. Give them a way to return or refer another traveler. | Suggested pilot signal: of 20 invitees, 10 submit a real trip, 5 open a provider for a suitable flight, and 3 of those who searched return on a later day within 30 days for a fare recheck or another trip. Record the counts and reasons. If results miss the mark, fix the largest drop-off before expanding. |
| Test a price after repeat use | Keep ordinary searches and provider links free. If users ask for help monitoring a decision, offer a one-trip watch, for example “for seven days, notify me if a flight arriving before noon falls below ₹8,000.” Offer a clear price, check frequency, expiry and opt-out. Reuse the existing tracking service after verifying delivery and quota behavior. Initially fulfil a few watches manually. | Offer it to ten eligible returning travelers as the cohort grows. Record actual purchases, useful alerts, refunds and delivery cost. Automate only after several people pay and contribution per sale is positive. If nobody pays, ask why and test a different benefit. |
| Expand distribution | Invite a second similar community or encourage satisfied users to share the planner. Compare channels by cost per traveler who reaches a useful result. | Expand while repeat use holds and the monthly spending ceiling leaves headroom. Call the service self-funding after receipts cover actual operating costs for three consecutive months. Track owner time separately before calling it profitable. |

The audience, sample sizes, thresholds and watch offer are proposed experiments. Travel demand is episodic. For longer-term retention, ask people who actually have another trip whether they chose the planner again. Generic fare alerts already have an established alternative, so ask which additional constraint or decision would justify payment. [Google Flights tracking features](https://support.google.com/travel/answer/6235879)

### Measure cost during the free pilot

- Record anonymous cohort, search submissions, qualifying results shown, provider opens, return days, billed API searches, model usage and notification deliveries. An outbound click measures interest. Use partner reporting for a confirmed booking. Keep raw queries and booking tokens out of analytics.
- Set both a monthly rupee ceiling and a provider-call allowance. Give each user a bounded number of searches and each watch a fixed expiry and polling limit. Include retries, round trips, background watches and smoke checks in the allowance. At the limit, pause new paid lookups and tell users when searches reopen. Check spending and use weekly.
- Reconcile hosting, domain, backups, monitoring, provider plans, model calls and alert delivery with invoices. Account for each bundled provider allowance once and model the next plan change. At review time SerpApi listed 250 free searches monthly and a $25 monthly tier for 1,000. One traveler can consume multiple billable searches, including booking-option lookups. [SerpApi pricing](https://serpapi.com/pricing) · [Booking options API](https://serpapi.com/google-flights-booking-options)
- **Illustrative break-even calculation.** Suppose hosting, fixed services and all free-user usage cost ₹1,500 in a month. A ₹99 trip watch with ₹24 in incremental provider, notification, payment and expected refund costs contributes ₹75. Covering the bill takes 20 paid watches that month. At a hypothetical 5% purchase rate that means 400 eligible travelers receiving the offer. Recalculate if serving that audience raises the free-user bill or moves the app into a higher provider tier. Replace all four assumptions with pilot data before buying traffic.

### Referral revenue is a second experiment

The existing flow hands travelers to an airline or travel agency. Budget zero referral income until a partner approves this app and traffic source, supports the selected itinerary and reports payable conversions. Use approved links only, disclose the commission and keep ranking tied to the traveler's constraints. Reconcile cancellations and actual payouts. For example, Skyscanner's published affiliate criteria include over 5,000 unique monthly visitors and exclude technology partners. Confirm eligibility directly before investing in an integration. [Skyscanner affiliate terms and eligibility](https://www.partners.skyscanner.net/product/affiliates)

## Executive assessment

The repository has substantial application code and deployment material, but it is not currently a releasable service. The July 2026 implementation notes describe completed feature work; they do not prove a current green CI run, a working public deployment, or successful user journey.

The immediate DevOps risk is fragmented deployment truth. The repo documents both a host-managed `systemd` + Caddy + SQLite topology and a Docker Compose + Caddy + API + PostgreSQL topology. The Compose production overlay runs Caddy in a container while the Caddyfile proxies to `127.0.0.1`, which points back to the Caddy container. The production overlay also inherits public Prometheus/Grafana port mappings from the base Compose file. These must be corrected before deployment.

The new `frontend-levasion/` currently calls a mocked `/v2/ask` graph. For the first release, this roadmap uses the existing `/ask` backend path and makes the new frontend a real client of that API. LangGraph `/v2/ask` remains a later migration until it uses real providers and persistent state.

## Current baseline

- Local `dev` and its cached `origin/dev` point to `f6f8c34` from 2026-07-28. The tracked worktree is clean, but the checkout contains untracked local artifacts, including a large `test_venv/`, Playwright reports/results, and several loose files.
- Local `main` is an ancestor of `dev`. Its cached `origin/main` is old, so this checkout cannot confirm the present state of remote `main`, CI, or auto-merge. Refresh remote refs before a release decision.
- Backend hardening and test counts are recorded in July notes. They are historical evidence, not a current execution result.
- CI has backend fast/slow tests, Postgres, lint, image import, dependency audits, Semgrep, ZAP, RAGAS-named checks, and one E2E test. The RAGAS checks return fixed mock scores; the E2E test can navigate after an error; the ZAP job is non-blocking. Frontend production build/typecheck/lint are not explicit CI gates.
- `deploy/terraform/aws/floci/` documents partial emulator coverage: SG/keypair Terraform resources and EC2 API behavior. It does not validate a real AWS instance or a production app deploy.
- A tracked `frontend/.env` has a non-empty `VITE_AUTH_TOKEN`. Treat it as exposed until reviewed. Vite client variables can be included in browser assets and must not contain private credentials.
- Existing `docs/deployment-topology.md`, `deploy/compose.prod.yml`, `deploy/Caddyfile`, backup docs, AWS docs, and tunnel overlay do not all describe one consistent production topology.

## Recommended first-user topology

Use **one small Linux VM running Docker Compose**, with a single API process and a private Compose network:

```text
Internet → Caddy (80/443) → static L'ÉVASION frontend + API service
                                      ├── PostgreSQL (private, persistent volume)
                                      └── Prometheus/Grafana (private operator access)
```

- Keep the API at one worker because queues and other state are process-local.
- Route Caddy to Compose service names, such as `api:8000` and `grafana:3000`; never use container `127.0.0.1` to reach another service.
- Publish only Caddy ports 80/443. Do not publish PostgreSQL, Prometheus, or Grafana to the public interface. Reach operator dashboards through a VPN, SSH tunnel, or an explicitly restricted admin path.
- Serve the built frontend from Caddy or a small static web container. Do not rely on Vite's development server in production.
- Keep Cloudflare Tunnel as an alternate ingress option. Do not run two competing ingress paths in the first release.
- Use PostgreSQL for this deployment because it is already present in the Compose stack and CI. Align the topology, persistence, backup, and runbook docs with this choice; retire the SQLite/systemd path from the first-release instructions.
- Create/confirm a modest monthly budget before provisioning a paid VM. Floci is useful for partial local IaC checks only.

This topology is a recommendation for the MVP. Creating cloud accounts, purchasing a domain, and provisioning paid resources remain owner-controlled steps.

## Milestones

### D0 — Preserve the repo and close secret exposure

**Actions**

1. Fetch/prune remote refs and record `dev`, `main`, and upstream ancestry. Do not infer current remote status from the stale cached `origin/main`.
2. Save a diff/list of all untracked work. Preserve useful artifacts before adding ignore rules or deleting anything.
3. Review tracked `frontend/.env` without copying values into logs. If `VITE_AUTH_TOKEN` grants real access, rotate it and remove it from the client build. If it was pushed publicly, follow the repository's secret incident procedure and assess historical exposure.
4. Ensure provider keys, admin tokens, DB credentials, tunnel tokens, user profiles, booking data, and local logs stay out of Git and Docker build context.
5. Add ignore rules for local virtualenvs and Playwright outputs after confirming those directories are reproducible. Keep lockfiles, fixtures, and sanitized reports.

**Exit gate**

- Current branch relationships are known from a fresh fetch.
- Real secrets are only injected server-side; the frontend has no privileged token.
- Every untracked item is preserved, ignored, committed intentionally, or deliberately removed.

### D1 — Freeze product path and deployment contract

**Actions**

1. Make `frontend-levasion/` the first-release UI and connect it to the legacy `/ask` endpoint.
2. Carry the user's actual query from Explore to Planner; align request and response types, SSE events, cancellation, errors, and booking-handoff data.
3. Keep the `/v2/ask` mock graph disabled or visibly marked internal until it is real.
4. Choose Docker Compose + PostgreSQL + Caddy as the sole first-release topology. Update `docs/deployment-topology.md`, `deploy/README-deploy.md`, `docs/environment-secrets-contract.md`, persistence docs, and runbooks to agree.
5. Define deployment configuration by environment: local, CI, staging, production. Validate required settings before release and fail closed for unsafe production configuration.
6. Define a versioned DB schema migration path before storing pilot data. The current hand-built schema changes need an explicit safe upgrade plan.

**Exit gate**

- One diagram, one Compose command, one env contract, one ingress, and one DB choice describe the actual production system.
- A reviewer can identify exactly which image and frontend build will be deployed.

### D2 — Build a reproducible release artifact

**Actions**

1. Build Python dependencies from the committed lockfile in Docker; currently the Dockerfile installs the unpinned `requirements.txt` instead of `requirements.lock`.
2. Add a production frontend build stage and serve its static output. Pin runtime base images and service images to maintained versions; avoid `latest` for Prometheus, Grafana, and cloudflared.
3. Run the API as non-root (already configured), one worker, with a read-only root filesystem where practical, explicit writable mounts, resource limits, and graceful shutdown.
4. Add container health checks for Postgres and API readiness. Gate API startup on DB health, not just container start order.
5. Publish immutable image tags keyed to the Git commit. Deploy that exact tag; do not make `latest` the deployment contract. Record commit SHA and build metadata in `/version`.
6. Produce an SBOM and scan the final image. Keep build logs and scan reports as CI artifacts without embedding secrets.

**Exit gate**

- A clean checkout builds the same versioned API and frontend artifact from lockfiles.
- The image starts with no local virtualenv, ignored file, or developer-only asset present in the build context.
- The deployed artifact can be traced to one commit SHA.

### D3 — Make CI a real release gate

**Actions**

1. Refresh and verify the branch protection/auto-merge configuration after confirming the current remote state.
2. Keep backend fast tests, Postgres-backed slow tests, lint, Semgrep, image import/build, and dependency audits. Run and inspect the current results; workflow presence alone is not evidence.
3. Add frontend typecheck, lint, production build, and deterministic API contract tests.
4. Repair the E2E journey so it passes only after the user's query produces a valid flight result and provider handoff. Assert that error states cannot navigate as if a booking succeeded.
5. Rename fixed-score evaluation tests as mocks or connect a real evaluator with an intentional model/key setup. Never label hardcoded values as RAGAS evaluation.
6. Decide which security checks block a release. The current ZAP job has `continue-on-error` and `fail_action: false`, so it is advisory despite being included in `needs`.
7. Add secret scanning, lockfile validation, and a deployment-config validation step (`docker compose config` with safe CI placeholders).
8. Add an explicit manual approval between staging verification and production deploy. CI should build and validate; deployment should promote the already-built artifact.

**Exit gate**

- A failed product, security, or artifact check blocks release according to a documented policy.
- Current CI evidence is attached to the exact release SHA.
- No mocked test is reported as live-provider or model-quality verification.

### D4 — Harden ingress, networking, and runtime secrets

**Actions**

1. Correct Caddy upstreams for a container network and route the static frontend plus API paths correctly.
2. Ensure only ports 80/443 are internet-facing. Remove public host mappings for 9090/3000 and confirm PostgreSQL has no public mapping.
3. Restrict `/debug/*`, `/health/deep`, `/health/keys`, `/metrics`, `/docs`, and Grafana to operator access. Verify the rule from an external network, not only from inside the VM.
4. Configure TLS, redirect HTTP to HTTPS, preserve request IDs, and support SSE without proxy buffering or short read timeouts.
5. Inject API keys and admin/database credentials through protected server-side files/secrets with restrictive ownership and permissions. Never put them in `VITE_*` variables or frontend artifacts.
6. Set CORS to the deployed UI origin, enforce request/body/rate limits, cap provider spend, and validate the app has one worker.
7. Review log redaction and retention for prompts, travel details, provider payloads, auth headers, and booking tokens.

**Exit gate**

- External scan confirms only intended ports/routes are reachable.
- Frontend bundle contains no server credentials.
- Streaming survives the actual public proxy path.

### D5 — Deploy staging and prove recovery

**Actions**

1. Provision staging from the selected IaC/host procedure with a cost budget, SSH restricted to the operator IP, and no long-lived unreviewed credentials.
2. Deploy the immutable image through Compose. Use persistent volumes for PostgreSQL and Caddy state; keep app data out of the container filesystem.
3. Configure the existing `pg_backup.sh` and `pg_restore_test.sh`; encrypt and copy backups off-host, set retention, and perform a restore drill.
4. Configure health checks on `/health/live` and `/health/ready`; use `/health/deep` diagnostically, not as a high-frequency liveness probe.
5. Confirm Prometheus scrapes the API from the private network and Grafana is operator-only. Send alert notifications to a tested destination.
6. Run the existing deployment smoke script against staging with real provider keys and a safe test route. Verify actual flights and provider handoff in a browser.
7. Exercise restart, failed-container recovery, backup restore, and rollback to the previous image SHA.

**Exit gate**

- Staging serves a real trip query end to end.
- Restore and rollback have been demonstrated, not merely documented.
- Monitoring sees API traffic and alerts reach the operator.

### D6 — Production pilot and first users

**Actions**

1. Review the pilot budget, privacy notice, provider quota, user support route, and rollback owner.
2. Promote the same immutable artifact that passed staging. Take a pre-deploy DB backup.
3. Run a production smoke query and verify selected flights hand off to the correct non-Google airline/OTA page.
4. Invite a small group first. Explain that the product finds options and transfers users to providers; it does not sell tickets, take payment, or guarantee availability.
5. Monitor error rate, degraded results, latency, provider spend, booking handoff success, and service restarts. Keep query retention minimal.
6. Pause invitations if the core search or handoff path fails, data is exposed, or costs exceed the agreed limit.
7. Record observed behavior and update README, portfolio copy, and status docs from production evidence.

**Exit gate**

- A first-time user can complete the documented journey without operator intervention.
- No critical privacy, security, reliability, or cost issue remains open.
- Claims, runbooks, and release status match the live service.

### D7 — Optional engineering work after reviewing the pilot

Prioritize the largest measured cause of abandonment or operating expense. Revisit LangGraph if interrupted plans or repeated provider calls justify the migration. In that case, implement real provider nodes, PostgreSQL checkpointing and restart/resume checks. Compare completion rates and provider cost with `/ask` before switching traffic.

## Release definition of done

- [ ] Fresh remote state and release SHA are recorded.
- [ ] Tracked client token exposure is resolved; all production secrets are server-side.
- [ ] One documented Compose topology runs the selected UI, API, DB, proxy, and operator monitoring.
- [ ] Caddy resolves container service names; only intended public ports are open.
- [ ] CI proves the successful query-to-provider-handoff journey and expected failure behavior.
- [ ] Exact immutable artifact passed staging and is the artifact promoted to production.
- [ ] Backup, restore, health, alerting, and rollback have current evidence.
- [ ] A small pilot completed with no critical issue and clear support/cost controls.

## Deferred until after the pilot

Payments, user accounts, broad planner refactoring, multi-worker scaling, distributed queues, full LangGraph replacement, AWS expansion beyond the chosen single VM, and analytics that are not needed to operate the pilot.

## Small free-user pilot: prepared plan (2026-12-10)

**Status:** prepared locally; not launched. No invitations have been sent and no traveler results exist yet. Invitations require the owner's approval of the audience and message. Actual results will be reported only after they occur.

**Proposed audience (owner approval required):** about 20 travelers with an upcoming trip in the next 2–8 weeks, recruited from one community Sid already has access to. Prefer domestic trips with a fixed arrival time or budget constraint. Start with five discovery conversations; invite the wider group only after the audience and message are approved.

**Free pilot scope:** Explore → Planner → `/ask` → selected provider handoff. Searches and provider links are free. No payments, accounts, ticket sales, guaranteed availability, or paid watches during this pilot.

**Measurement definitions (anonymous):**
- `search_submitted`: one accepted Planner submission. The browser emits the event; duplicate `/ask` admissions are separately counted by `ask_admission_total`.
- `useful_result`: one completed `/ask` response with at least one displayable flight and no terminal error or no-flights reason. Server metric: `trip_result_outcomes_total{outcome="useful"}`; browser event: `useful_result`.
- `selected_provider_open`: one click on the selected flight row's provider link (`provider_open`). No URL is stored.
- `return_visit`: one visit on a later UTC day than the browser's last-visit cookie (`return_visit`). The cookie contains only the last visit date; no visitor ID.
- `provider_attempt`: one outbound SerpAPI `/search` call (flight search, booking options or health probe) counted by `airline_attempts_per_request_sum` + `booking_options_outbound_attempts_total` + `airline_health_outbound_attempts_total`. `/account.json` quota probes are excluded. The persisted pilot allowance count is the monthly cap ledger.
- `provider_search_endpoint_calls`: the provider usage report's `/search` endpoint count for the same UTC period. Reconcile it with the metric sum; the real report is owner-provided.

**Privacy rules:** analytics request bodies contain only `{event}` and use `authMode: omit`, so no bearer token is sent. The browser fixture asserts no Authorization header, no query text and no booking URL. The server stores daily `(event_day, event_name, count)` rows only. The return-visit cookie is an anonymous date, HttpOnly/SameSite, with no visitor ID. Feedback responses are separate and consented.

**Local verification (2026-12-10):**
- `frontend-levasion/tests/e2e/pilot-analytics.spec.ts` → 1 passed; full Playwright suite → 9 passed. It asserts exactly one each of `visit`, `search_submitted`, `useful_result`, `provider_open`; event bodies contain only `event`; no Authorization header, query text or booking URL.
- `tests/test_pilot_analytics.py` → 3 passed: daily counts, extra-field rejection (`422`), and return-visit cookie behavior.
- `scripts/reconcile_provider_usage.py` requires paired Prometheus start/end snapshots plus ordered `window_start`/`window_end` in the provider report; matching fixture `metric_attempts=3 provider_search_endpoint_calls=3 delta=0` → exit 0, mismatch → exit 1, and counter reset → exit 2. The actual provider usage report requires owner-approved provider credentials/quota. Anonymous analytics events remain replayable and are directional evidence only.

**Pilot cost ledger (no actual rows yet):**

| UTC day | Searches | Useful results | Provider opens | Return visits | Provider attempts | Provider search-endpoint calls | Provider cost | Model cost | Infra/notifications | Net |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| — | — | — | — | — | — | — | — | — | — | — |

The pilot is free, so net is negative by design. The owner-approved monthly provider ceiling and `PILOT_SERPAPI_MONTHLY_ATTEMPT_LIMIT` bound spend. Keep provider usage/invoices beside the metric counts; a provider click is interest, not a sale. Replace the illustrative break-even in the earlier section with observed data before drawing a cost conclusion.

**Invitation draft (do not send until the owner approves the audience and message):**

> Subject: Would you try a free flight-planning pilot for your upcoming trip?
>
> Hi <name> — I'm testing a small, free tool for people already planning a trip. You describe the trip, it compares real flight options, and it opens the airline/OTA page for the flight you choose. It doesn't sell tickets, take payment, or guarantee availability. Would you try it for your upcoming <route/date> trip and answer five short questions? I'll use anonymous usage counts only; I won't publish your query or booking link. You can stop at any time. — Sid

Send from an owner-approved account, include the privacy note and a support reply route, and never add tracking parameters, tokens or booking URLs to the message.

**Feedback questions (after the traveler uses the pilot):**
1. What trip were you planning, and which constraint mattered most (arrival time, price, baggage, stops)?
2. Which flight did you choose, and what made it better than the others?
3. What did you check elsewhere, and why?
4. Did the provider link open the itinerary you selected? Did the fare/availability match?
5. What was confusing, missing or slower than your usual process?
6. Would you return for a fare recheck or another trip? What would make you return?
7. If offered later, would a one-trip watch at a disclosed price interest you? (No payment now.)

**Readiness and dependencies:** local search/handoff, production UI direct refresh, Caddy API/SSE, backup/restore/mismatch and rollback evidence are recorded in `docs/LUNA-EXECUTION.md`. Set `PILOT_ANALYTICS_COOKIE_SECURE=1` on HTTPS staging. Rebuild the tested image after committing the analytics files; the order 7 image predates them. The live staging check is blocked on an owner-approved host/domain/TLS/SSH, registry credentials plus the tested image digest, staging secrets (PostgreSQL password, `ADMIN_TOKEN`, pilot invite tokens, `SERPAPI_KEY_n`, LLM/Grafana credentials), and an approved provider quota and `PILOT_SERPAPI_MONTHLY_ATTEMPT_LIMIT`. No invitations until the audience and message are approved; no actual traveler results exist yet.
