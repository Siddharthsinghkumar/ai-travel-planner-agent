#!/usr/bin/env bash
set -euo pipefail

# Public staging smoke test. Default mode never invokes a provider.
usage() {
  echo "Usage: BASE_URL=https://travel.example.com $0"
  echo "   or: $0 https://travel.example.com"
  echo "Modes: SMOKE_MODE=safe (default), fixture (localhost only), provider"
  echo "Provider mode requires SMOKE_ALLOW_PROVIDER=1."
}
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then usage; exit 0; fi
BASE_URL="${BASE_URL:-${1:-}}"
if [[ -z "${BASE_URL}" ]]; then usage; exit 2; fi
BASE_URL="${BASE_URL%/}"
INSECURE_TLS="${INSECURE_TLS:-0}"
SMOKE_MODE="${SMOKE_MODE:-safe}"
if [[ "${SMOKE_MODE}" != "safe" && "${SMOKE_MODE}" != "fixture" && "${SMOKE_MODE}" != "provider" ]]; then
  echo "ERROR: SMOKE_MODE must be safe, fixture, or provider."; exit 2
fi
if [[ "${SMOKE_MODE}" == "provider" && "${SMOKE_ALLOW_PROVIDER:-0}" != "1" ]]; then
  echo "ERROR: provider mode requires explicit SMOKE_ALLOW_PROVIDER=1."; exit 2
fi
if [[ "${SMOKE_MODE}" == "fixture" && ! "${BASE_URL}" =~ ^https?://(127\.0\.0\.1|localhost|\[::1\])(:[0-9]+)?(/|$) ]]; then
  echo "ERROR: fixture mode is restricted to localhost/loopback BASE_URL."; exit 2
fi
if [[ "${SMOKE_MODE}" == "provider" ]]; then
  if [[ -z "${SMOKE_ORIGIN:-}" || -z "${SMOKE_DESTINATION:-}" || -z "${SMOKE_DATE:-}" ]]; then
    echo "ERROR: provider mode requires SMOKE_ORIGIN, SMOKE_DESTINATION, and SMOKE_DATE."; exit 2
  fi
  if [[ ! "${SMOKE_ORIGIN}" =~ ^[A-Za-z]{3}$ || ! "${SMOKE_DESTINATION}" =~ ^[A-Za-z]{3}$ || ! "${SMOKE_DATE}" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}$ ]]; then
    echo "ERROR: provider mode requires three-letter airport codes and a YYYY-MM-DD date."; exit 2
  fi
  SMOKE_ORIGIN="${SMOKE_ORIGIN^^}"
  SMOKE_DESTINATION="${SMOKE_DESTINATION^^}"
fi
# Ignore user .curlrc so local curl defaults cannot enable redirects or change
# the bounded retry/smoke policy.
CURL_COMMON=(-q -sS --connect-timeout 5 --max-time 30)
if [[ "${INSECURE_TLS}" == "1" ]]; then CURL_COMMON+=(-k); fi
# Render's free web services can briefly return a connection timeout/502 while
# waking. Retry only idempotent GET probes; POSTs (including provider mode) must
# remain single-shot so a smoke check cannot duplicate paid work.
CURL_GET_COMMON=("${CURL_COMMON[@]}" --retry 3 --retry-delay 2 --retry-max-time 20 --retry-all-errors)
tmpdir="$(mktemp -d /tmp/deploy_smoke.XXXXXX)"
trap 'rm -rf "$tmpdir"' EXIT

request() {
  local method="$1" path="$2" out_file="$3" body_file="${4:-}"
  local -a curl_args=("${CURL_COMMON[@]}")
  if [[ "${method}" == "GET" ]]; then curl_args=("${CURL_GET_COMMON[@]}"); fi
  if [[ -n "${body_file}" ]]; then
    curl "${curl_args[@]}" -X "${method}" -H "Content-Type: application/json" --data @"${body_file}" -o "${out_file}" -w "%{http_code}" "${BASE_URL}${path}"
  else
    curl "${curl_args[@]}" -X "${method}" -o "${out_file}" -w "%{http_code}" "${BASE_URL}${path}"
  fi
}
check_status() {
  local label="$1" method="$2" path="$3" expected="$4" body_file="${5:-}"
  local output="${tmpdir}/$(echo "${label}" | tr '/ ' '__').body" code
  code="$(request "${method}" "${path}" "${output}" "${body_file}" || true)"
  if [[ "${code}" != "${expected}" ]]; then
    echo "ERROR: ${label} returned HTTP ${code:-no-response}; expected ${expected}."; return 1
  fi
  echo "PASS: ${label} (${code})"
}
check_planner() {
  local headers="${tmpdir}/planner.headers" body="${tmpdir}/planner.body" code
  curl "${CURL_GET_COMMON[@]}" -D "${headers}" -o "${body}" -w "%{http_code}" "${BASE_URL}/planner" >"${tmpdir}/planner.code" || true
  code="$(cat "${tmpdir}/planner.code")"
  if [[ "${code}" != "200" ]] || ! grep -Eiq '^content-type:[[:space:]]*text/html([;[:space:]]|$)' "${headers}" || ! grep -Eiq '<!doctype[[:space:]]+html|<html([[:space:]>])' "${body}"; then
    echo "ERROR: SPA /planner did not return an HTML document (HTTP ${code:-no-response})."; return 1
  fi
  echo "PASS: SPA /planner (200 HTML)"
}

echo "==> Smoke checks (mode=${SMOKE_MODE})"
check_status "health/live" GET /health/live 200
check_status "health/ready" GET /health/ready 200
check_planner
case "${SMOKE_MODE}" in
  safe)
    invalid_req="${tmpdir}/invalid.json"; printf '{}\n' > "${invalid_req}"
    check_status "ask validation (no provider)" POST /ask 422 "${invalid_req}"
    ;;
  fixture)
    fixture_req="${tmpdir}/fixture.json"
    printf '%s\n' '{"origin":"AAA","destination":"BBB","date":"2099-01-01","trip_type":"one-way","user_query":"fixture smoke"}' > "${fixture_req}"
    check_status "fixture search/handoff" POST /ask 200 "${fixture_req}"
    ;;
  provider)
    provider_req="${tmpdir}/provider.json"
    printf '{"origin":"%s","destination":"%s","date":"%s","trip_type":"one-way","user_query":"Find a one-way flight."}\n' \
      "${SMOKE_ORIGIN}" "${SMOKE_DESTINATION}" "${SMOKE_DATE}" > "${provider_req}"
    check_status "provider query check" POST /ask 200 "${provider_req}"
    ;;
esac
echo "==> Smoke PASS (public health, SPA route, and ${SMOKE_MODE} application check)."
