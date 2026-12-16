# Pilot release review

Review date 2026-12-16. Render deployment `dep-dchbm85g1s2s73bvhegg` used commit [`312317333d98f94111c71864a4e47171c42cf423`](https://github.com/). The release was manually deployed from Render source with automatic deployment disabled. Twelve CI checks passed. Five checks were skipped, covering image build, scan, SBOM, auto-merge, and promote. This record does not treat skipped checks as evidence.

## Release evidence

Public smoke covered `/`, `/planner`, `/profile`, and `/checkout` at 390px and 1440px. Each returned HTTP 200. Images and fonts loaded, with no observed horizontal overflow. `/health/live` and `/health/ready` returned 200. No live search or booking was claimed, and no provider spend occurred.

The new Digital Concierge is a LOCAL revision only. Before shipping it, verify that private travel requests never enter URLs, that only non-sensitive navigation state such as `#explore` is used, and that request, loading, error, cancellation, and retry states are observable without duplicate submissions.

## User-interface risk and acceptance

The [Front-End Checklist](https://github.com/thedaviddias/Front-End-Checklist) and [Vercel agent skills](https://github.com/vercel-labs/agent-skills) provide the baseline review. Apply the [Web Interface Guidelines](https://vercel-labs.github.io/web-interface-guidelines/) and its [command reference](https://raw.githubusercontent.com/vercel-labs/web-interface-guidelines/main/command.md) to `App.tsx` and `pages/Explore`.

Acceptance requires keyboard access to every interactive surface, Escape closing transient UI, return focus to the invoking control, explicit image dimensions, lazy loading below-fold images, page metadata, and reduced-motion behavior. Test these at narrow and wide viewports with keyboard and screen-reader smoke.

## API and booking risk

The [Zalando REST guidelines](https://opensource.zalando.com/restful-api-guidelines/#must-specify-success-and-error-responses) and [Microsoft API error guidance](https://github.com/microsoft/api-guidelines/blob/vNext/azure/Guidelines.md#handling-errors) should shape the `/ask` contract in `api/app.py`. Document JSON responses, `202` acceptance, `401` with `WWW-Authenticate`, `429` with `Retry-After`, and SSE framing. Once headers are sent, in-band errors are expected. Add tests for terminal stream failures and duplicate-request prevention.

For `api/routes_booking_tracking.py` and `api/services_booking_tracking.py`, document and test expected business failures with `success=false` separately from transport or provider outages. A business failure may be HTTP 200 by contract.

## Security and operations gate

The [OWASP ASVS 5.0](https://github.com/OWASP/ASVS/tree/v5.0.0) review flags static bearer mapping in `core/auth.py`, persistent local storage without TTL in `frontend-levasion/src/lib/api.ts`, and local token clearing without server revocation. Prioritize short-lived, expiring, revocable sessions and attach release evidence before broader access.

Use the [FastAPI deployment guidance](https://github.com/fastapi/full-stack-fastapi-template/blob/master/deployment.md) to verify migration safety, a versioned disposable Postgres upgrade, and backup/restore proof for the intended Neon setup. No production restore claim is made. Record that `.github/workflows/ci.yml` image gates are conditional and ZAP is advisory. Distinguish manual Render source rebuild evidence from registry-image evidence.
