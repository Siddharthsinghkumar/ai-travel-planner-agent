# Render + Neon pilot handoff

This is a reviewed deployment manifest for one Render Docker web service on the
free plan in Singapore. It does not create a Render database, worker, cron job,
release hook, or paid resource. Neon is an externally managed dependency and
must be created/selected separately in its Singapore region on the owner's
chosen plan.

The Blueprint is [render.yaml](../render.yaml). Render's primary references for
the fields used here are the [Blueprint YAML reference](https://render.com/docs/blueprint-spec)
and [health checks](https://render.com/docs/health-checks). `autoDeployTrigger:
'off'` is intentional: review the image and configuration before each deploy.

## Before creating the service

1. Create or select a Neon database in Singapore. Copy its **pooled or direct
   PostgreSQL connection string** and ensure it includes `sslmode=require`.
   The application uses SQLAlchemy/`psycopg2`, so use a PostgreSQL URL, not a
   Neon HTTP/Data API URL. Do not commit the URL.
2. Create a long random pilot invite token and set
   `AUTH_BEARER_TOKENS` as `principal_id:token` (the token must not contain a
   colon). Create a separate random `ADMIN_TOKEN`. Keep both server-side.
   For example, generate values locally without putting them in the shell
   history or repository (`openssl rand -hex 32`), then paste them only into
   the protected Render Dashboard fields. The pilot browser must send its
   invite as `Authorization: Bearer <token>`; it is not a `VITE_*` build value.
3. Initial provisioning is provider-free: this Blueprint prompts only for the
   Neon URL, pilot invite mapping, and admin token. Do not add provider keys or
   submit live searches during provisioning. For a separately approved pilot
   window, add `CLOUD_LLM_MODEL=gemini-3.5-flash-lite` and matching `GEMINI_KEY_1` together in
   Render, then add `SERPAPI_KEY_1` for live flight/booking flows. Weather is
   optional; add `WEATHER_KEY_1` only when explicitly authorized. Cloud APIs can
   incur provider-side charges; Render's free service plan does not make those
   APIs free. No Duffel/Amadeus variables are part of this pilot.

## Dashboard flow

Create a Blueprint from the repository's `dev` branch (or the reviewed `main`
branch when promoted) and review the proposed diff. On the
initial sync, supply the three `sync: false` values in the Render Dashboard. Confirm
that the service is `free`, `singapore`, one instance, and that no database or
worker resource is proposed. Keep `autoDeployTrigger` off until the owner has
reviewed the commit.

Set `DATABASE_URL` to the Neon URL, including TLS (`sslmode=require`). With
`ENFORCE_SECRET_ENV_VALIDATION=1`, startup requires a non-placeholder
`DATABASE_URL`; it does not require provider keys or a cloud model at startup.
The initial `cloud_only` configuration remains unavailable for `/ask` until
the separately approved provider activation. After adding the model and keys,
restart/redeploy the service before authorized acceptance checks.
`ALLOWED_ORIGINS` is intentionally omitted: bundled
frontend/API traffic is same-origin, so a guessed Render hostname is
unnecessary; add an explicit origin only if a future separate frontend is
introduced.

On a brand-new empty Neon database, application startup calls SQLAlchemy
`create_all()` and creates the current ORM tables. There is no Render predeploy
migration hook in this free-plan Blueprint. For a later schema-affecting
release, follow the repository's reviewed operator migration procedure and
backup policy; do not run an unreviewed migration against pilot data. The
versioned migration command is intentionally explicit:
`python -m core.pilot_schema_migrations --confirm-pilot-migration`.

The service bundles `frontend-levasion/dist` in the existing Dockerfile and the
backend agent's `SERVE_FRONTEND=1` change will make browser traffic same-origin.
Cloudflare, if used, remains a separate DNS/proxy layer in front of Render:
point the chosen hostname to Render, use HTTPS, and do not make Cloudflare a
second application origin. Never expose `/health/deep`, `/health/keys`, admin,
or debug routes through a public bypass.

## Safe checks

Run this locally without credentials or network access:

```bash
venv/bin/python scripts/render_preflight.py --docker-context
venv/bin/pytest -q tests/test_render_preflight_manifest.py
```

After a reviewed deploy, verify only the no-provider route first:

```bash
curl -fsS https://YOUR_HOST/health/live
curl -fsS https://YOUR_HOST/health/ready
```

Do not call `/health/deep` as a deploy probe; it can contact external
providers. Do not exercise `/ask`, booking, or live search until the owner
authorizes provider activation, adds the model and keys together, and confirms
provider budgets.

## Cost and free-plan caveats

“Free” is a configuration choice, not a billing guarantee. Render and Neon can
change eligibility, sleep/cold-start behavior, quotas, retention, or pricing;
an owner must review the current provider dashboards and disable upgrades or
paid add-ons. Free web instances may sleep, so the first request can be slow or
readiness can take time after a cold start. The manifest sets both monthly
pilot caps to `4` outbound attempts (including retries) for the pilot and each
traveler; change them only through an explicit review.
