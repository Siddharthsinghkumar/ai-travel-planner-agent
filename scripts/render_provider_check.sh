#!/usr/bin/env bash
set -euo pipefail

# Authenticated, no-spend Render rollout check. Both endpoints are diagnostic
# reads; neither contacts Gemini, SerpAPI, or another external provider.
BASE_URL="${BASE_URL:-${1:-}}"
ADMIN_TOKEN_VALUE="${ADMIN_TOKEN_VALUE:-}"
if [[ -z "${BASE_URL}" || -z "${ADMIN_TOKEN_VALUE}" ]]; then
  echo "Usage: ADMIN_TOKEN_VALUE='<operator token>' BASE_URL=https://<render-host> $0" >&2
  exit 2
fi
BASE_URL="${BASE_URL%/}"
# Never send an operator token over cleartext or to a URL containing userinfo.
# HTTP is permitted only for loopback fixtures used by keyless local tests.
if [[ "${BASE_URL}" == *"@"* || "${BASE_URL}" == *"?"* || "${BASE_URL}" == *"#"* ||
      ! "${BASE_URL}" =~ ^https://[^/]+$ &&
      ! "${BASE_URL}" =~ ^http://(127\.0\.0\.1|localhost|\[::1\])(:[0-9]+)?$ ]]; then
  echo "ERROR: BASE_URL must be an HTTPS origin (or an HTTP loopback origin for local tests)." >&2
  exit 2
fi
tmpdir="$(mktemp -d /tmp/render_provider_check.XXXXXX)"
trap 'rm -rf "$tmpdir"' EXIT
auth_header="${tmpdir}/auth.header"
umask 077
printf 'X-Admin-Token: %s\n' "${ADMIN_TOKEN_VALUE}" >"${auth_header}"

get_diagnostic() {
  local path="$1" output="$2" code
  # -q must be the first curl option: ignore user .curlrc, which could enable
  # redirects or otherwise alter where the operator header is sent.
  if ! code="$(curl -q -sS --connect-timeout 8 --max-time 20 \
    --max-redirs 0 -H "@${auth_header}" \
    -o "${output}" -w '%{http_code}' "${BASE_URL}${path}")"; then
    echo "ERROR: ${path} transport failed; verify service availability." >&2
    exit 1
  fi
  if [[ "${code}" != "200" ]]; then
    echo "ERROR: ${path} returned HTTP ${code:-no-response}; verify ADMIN_TOKEN_VALUE and service availability." >&2
    exit 1
  fi
}

get_diagnostic /llm/options "${tmpdir}/llm-options.json"
get_diagnostic /health/keys "${tmpdir}/health-keys.json"

if ! jq -e '
  (.provider_status | type == "object") and
  (.provider_status.gemini | type == "object") and
  (.provider_status.gemini.configured | type == "boolean") and
  (.provider_status.gemini.usable | type == "boolean") and
  (.defaults.cloud_provider == "gemini") and
  (.cloud_usable | type == "boolean")
' "${tmpdir}/llm-options.json" >/dev/null || ! jq -e '
  (.serpapi | type == "array") and
  all(.serpapi[]; type == "object" and (.active | type == "boolean"))
' "${tmpdir}/health-keys.json" >/dev/null; then
  echo "ERROR: diagnostic response shape is invalid; refusing to infer provider readiness." >&2
  exit 1
fi

gemini_configured="$(jq -r '.provider_status.gemini.configured' "${tmpdir}/llm-options.json")"
gemini_usable="$(jq -r '.provider_status.gemini.usable' "${tmpdir}/llm-options.json")"
cloud_usable="$(jq -r '.cloud_usable' "${tmpdir}/llm-options.json")"
serpapi_active="$(jq '[.serpapi[] | select(.active == true)] | length' "${tmpdir}/health-keys.json")"

echo "Render diagnostic reads passed (no provider calls made)."
echo "Gemini: configured=${gemini_configured} usable=${gemini_usable} cloud_usable=${cloud_usable}"
echo "SerpAPI: active_key_slots=${serpapi_active} (quota/billing not probed)"

failed=0
if [[ "${gemini_configured}" != "true" || "${gemini_usable}" != "true" || "${cloud_usable}" != "true" ]]; then
  echo "FAIL: cloud_only rollout requires a configured and usable Gemini provider." >&2
  failed=1
fi
if [[ "${serpapi_active}" -lt 1 ]]; then
  echo "FAIL: pilot flight search requires at least one active SerpAPI key slot." >&2
  failed=1
fi
if [[ "${failed}" -ne 0 ]]; then exit 1; fi
echo "PASS: Gemini and SerpAPI configuration are present for pilot rollout."
