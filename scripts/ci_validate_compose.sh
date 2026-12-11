#!/usr/bin/env bash
set -euo pipefail

# Validate the production overlay without reading any developer or server
# credentials. Every file below is disposable and contains no secret value.
#
# This gate is offline: `docker compose config` only resolves the model, so no
# image is pulled, no container is created and no network port is opened.
#
# What it asserts (each assertion has failed at least once in review):
#   1. docker-compose.yml + deploy/compose.prod.yml resolve without errors for a
#      complete, disposable set of production inputs.
#   2. The api service runs the pre-built ${API_IMAGE} (the tested digest/tag)
#      and the overlay resets `build:` — production never builds on the host.
#   3. Only caddy publishes host ports. api, postgres, prometheus and grafana are
#      reset to `ports: !reset []` and are reachable only on the private Compose
#      network (or through the SSH tunnel).
#   4. Required production inputs stay required: unsetting API_IMAGE or
#      TRAVEL_DOMAIN makes resolution fail, so a missing value can never fall
#      back to a developer default.
#
# The monitoring profile is enabled so prometheus/grafana — also production
# services — are part of the resolved model that gets asserted below.

if ! command -v docker >/dev/null 2>&1; then
  echo "docker CLI not found; this gate needs Docker Compose v2" >&2
  exit 1
fi
if ! command -v python3 >/dev/null 2>&1; then
  echo "python3 not found; this gate uses it to inspect the resolved Compose model" >&2
  exit 1
fi

# Always resolve the compose files next to this script, never relative to the
# caller's working directory.
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

compose=(docker compose -f docker-compose.yml -f deploy/compose.prod.yml --profile monitoring)

fixture_dir="$(mktemp -d)"
trap 'rm -rf "$fixture_dir"' EXIT

api_env_file="$fixture_dir/api.env"
postgres_password_file="$fixture_dir/postgres-password"
grafana_user_file="$fixture_dir/grafana-user"
grafana_password_file="$fixture_dir/grafana-password"
frontend_dir="$fixture_dir/frontend-dist"
backup_dir="$fixture_dir/backups"
mkdir -p "$frontend_dir" "$backup_dir"
touch "$api_env_file" "$postgres_password_file" "$grafana_user_file" "$grafana_password_file"

export API_ENV_FILE="$api_env_file"
export POSTGRES_PASSWORD_FILE="$postgres_password_file"
export GRAFANA_ADMIN_USER_FILE="$grafana_user_file"
export GRAFANA_ADMIN_PASSWORD_FILE="$grafana_password_file"
export FRONTEND_DIST_DIR="$frontend_dir"
export BACKUP_DIR="$backup_dir"
export API_IMAGE='ghcr.io/example/llm-travel-agent@sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa'
export DATABASE_URL='postgresql://ci_user:ci_password@postgres:5432/ci_db'
export POSTGRES_USER='ci_user'
export POSTGRES_DB='ci_db'
export TRAVEL_DOMAIN='ci.example.test'
export TLS_ACME_EMAIL='ci@example.test'

# 1. The overlay must resolve at all.
"${compose[@]}" config --quiet

# 2-3. Structural assertions on the resolved model (JSON keeps this readable and
# avoids depending on the ordering/formatting of the YAML text output).
resolved_config="$fixture_dir/resolved-config.json"
"${compose[@]}" config --format json >"$resolved_config"

python3 - "$resolved_config" <<'PY'
import json
import os
import sys

config = json.load(open(sys.argv[1], encoding="utf-8"))
services = config.get("services") or {}
expected_image = os.environ["API_IMAGE"]
errors: list[str] = []


def check(condition: bool, message: str) -> None:
    if not condition:
        errors.append(message)


expected_services = {"api", "caddy", "postgres", "prometheus", "grafana"}
missing = expected_services - set(services)
extra = set(services) - expected_services
check(not missing, f"resolved config is missing services: {sorted(missing)}")
check(not extra, f"resolved config has unexpected services: {sorted(extra)}")

api = services.get("api") or {}
check(
    api.get("image") == expected_image,
    f"api.image should be the tested ${'{'}API_IMAGE{'}'} ({expected_image!r}), got {api.get('image')!r}",
)
check(not api.get("build"), "api.build must be reset by the production overlay (no host builds in prod)")
check(not (api.get("ports") or []), f"api must not publish host ports, got {api.get('ports')!r}")

publishers = {name: (svc.get("ports") or []) for name, svc in services.items() if svc.get("ports")}
check(
    set(publishers) == {"caddy"},
    f"only caddy may publish host ports, got {sorted(publishers)}",
)
caddy_ports = publishers.get("caddy") or []
check(
    sorted(str(port.get("published")) for port in caddy_ports) == ["443", "80"],
    f"caddy should publish exactly host ports 80 and 443, got {caddy_ports!r}",
)
check(
    all(port.get("target") in {80, 443, "80", "443"} for port in caddy_ports),
    f"caddy published ports should target container ports 80/443, got {caddy_ports!r}",
)

if errors:
    for error in errors:
        print(f"FAIL: {error}", file=sys.stderr)
    sys.exit(1)
print(f"OK: {len(services)} services resolved; only caddy publishes host ports (80, 443)")
print(f"OK: api runs the tested image {expected_image} with build: reset")
PY

# 4. Required production inputs must fail closed when they are missing.
expect_config_failure() {
  local variable="$1"
  local log="$fixture_dir/negative-${variable}.log"
  if env -u "$variable" "${compose[@]}" config --quiet >"$log" 2>&1; then
    echo "FAIL: compose config resolved with $variable unset; the gate is not required" >&2
    exit 1
  fi
  if ! grep -q "$variable" "$log"; then
    echo "FAIL: unsetting $variable failed for the wrong reason (error does not name it):" >&2
    cat "$log" >&2
    exit 1
  fi
  echo "OK: unset $variable -> non-zero exit naming $variable"
}

expect_config_failure API_IMAGE
expect_config_failure TRAVEL_DOMAIN

echo "Production Compose configuration is valid with disposable CI fixtures."
