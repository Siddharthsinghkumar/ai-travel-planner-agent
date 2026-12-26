"""Keyless, offline checks for the reviewed Render pilot blueprint.

This checks repository intent only. It does not contact Render, Neon, or any
provider, and it never prints environment values.
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys

import yaml


ROOT = pathlib.Path(__file__).resolve().parents[1]
BLUEPRINT = ROOT / "render.yaml"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docker-context", action="store_true", help="also scan tracked files for secret-like names")
    parser.add_argument("--blueprint", type=pathlib.Path, default=BLUEPRINT, help="blueprint path (for synthetic/offline tests)")
    args = parser.parse_args()
    errors: list[str] = []
    blueprint_path = args.blueprint.resolve()
    text = blueprint_path.read_text(encoding="utf-8")

    try:
        document = yaml.safe_load(text) or {}
    except yaml.YAMLError as exc:
        errors.append(f"invalid YAML: {exc.__class__.__name__}")
        document = {}

    services = document.get("services") if isinstance(document, dict) else None
    if not isinstance(services, list) or len(services) != 1:
        errors.append("blueprint must declare exactly one service")
        service = {}
    else:
        service = services[0] if isinstance(services[0], dict) else {}
    if service.get("type") != "web":
        errors.append("blueprint service must be type web")
    if service.get("runtime") != "docker":
        errors.append("blueprint service must use Docker runtime")
    if service.get("branch") != "dev":
        errors.append("blueprint service must pin reviewed dev branch")
    if service.get("plan") != "free":
        errors.append("blueprint service must use free plan")
    if service.get("region") != "singapore":
        errors.append("blueprint service must use Singapore region")
    if service.get("numInstances") != 1:
        errors.append("blueprint service must set numInstances to 1")
    if service.get("autoDeployTrigger") != "off":
        errors.append("blueprint must quote/set autoDeployTrigger to off")
    if service.get("healthCheckPath") != "/health/live":
        errors.append("blueprint must use no-provider /health/live")
    forbidden_service_fields = {
        "disk",
        "initialDeployHook",
        "maxShutdownDelaySeconds",
        "preDeployCommand",
        "startCommand",
    }
    present_forbidden = forbidden_service_fields.intersection(service)
    if present_forbidden:
        errors.append("blueprint contains forbidden free-pilot fields: " + ", ".join(sorted(present_forbidden)))
    if isinstance(document, dict) and document.get("databases"):
        errors.append("blueprint declares a Render database; Neon must remain external")

    env_vars = service.get("envVars") if isinstance(service, dict) else None
    env_map: dict[str, dict] = {}
    if not isinstance(env_vars, list):
        errors.append("service envVars must be a list")
    else:
        for item in env_vars:
            if not isinstance(item, dict) or not isinstance(item.get("key"), str):
                errors.append("each envVar must have a string key")
                continue
            key = item["key"]
            if key in env_map:
                errors.append(f"duplicate envVar key: {key}")
            env_map[key] = item

    required_values = {
        "PILOT_RELEASE_GATE": "1",
        "LLM_MODE": "cloud_only",
        "CLOUD_PROVIDER_CHAIN": "gemini",
        "CLOUD_PROVIDER": "gemini",
        "CLOUD_LLM_MODEL": "gemini-3.5-flash-lite",
        "GEMINI_MODEL": "gemini-3.5-flash-lite",
        "PLANNER_PREWARM": "0",
        "PRICE_TRACKER_ENABLED": "0",
        "RUN_KEY_REFRESH": "0",
        "SERVE_FRONTEND": "1",
        # The reviewed Render pilot budget: four outbound attempts per month
        # for the pilot and for each invited traveler. Generic/local preflight
        # tests intentionally continue to exercise other cap values.
        "PILOT_SERPAPI_MONTHLY_ATTEMPT_LIMIT": "4",
        "PILOT_TRAVELER_MONTHLY_ATTEMPT_LIMIT": "4",
    }
    for key, expected in required_values.items():
        if env_map.get(key, {}).get("value") != expected:
            errors.append(f"{key} must have value {expected!r}")
    for key in ("PILOT_SERPAPI_MONTHLY_ATTEMPT_LIMIT", "PILOT_TRAVELER_MONTHLY_ATTEMPT_LIMIT"):
        raw = env_map.get(key, {}).get("value")
        try:
            valid_positive = int(raw) > 0
        except (TypeError, ValueError):
            valid_positive = False
        if not valid_positive:
            errors.append(f"{key} must be a positive integer")
    try:
        traveler_cap = int(env_map.get("PILOT_TRAVELER_MONTHLY_ATTEMPT_LIMIT", {}).get("value", 0))
        pilot_cap = int(env_map.get("PILOT_SERPAPI_MONTHLY_ATTEMPT_LIMIT", {}).get("value", 0))
    except (TypeError, ValueError):
        traveler_cap = pilot_cap = 0
    if traveler_cap > pilot_cap:
        errors.append("traveler cap cannot exceed pilot cap")
    for key in ("DATABASE_URL", "AUTH_BEARER_TOKENS", "ADMIN_TOKEN"):
        if env_map.get(key, {}).get("sync") is not False:
            errors.append(f"{key} must be dashboard-entered with sync: false")
    unexpected_secret_prompts = {
        key for key, item in env_map.items()
        if item.get("sync") is False
        and key not in {
            "DATABASE_URL", "AUTH_BEARER_TOKENS", "ADMIN_TOKEN",
        }
    }
    if unexpected_secret_prompts:
        errors.append("unexpected dashboard prompts: " + ", ".join(sorted(unexpected_secret_prompts)))

    if re.search(r"(?:sk-|AIza|postgres(?:ql)?://[^\s]+:[^\s]+@)", text, re.IGNORECASE):
        errors.append("blueprint contains a secret-like literal")

    dockerfile = ROOT / "Dockerfile"
    docker_text = dockerfile.read_text(encoding="utf-8")
    if not re.search(r"HEALTHCHECK[\s\S]*?/health/live", docker_text):
        errors.append("Dockerfile healthcheck is not the no-provider /health/live route")
    if "${PORT:-8000}" not in docker_text:
        errors.append("Dockerfile healthcheck does not honor PORT with an 8000 fallback")

    if args.docker_context:
        import subprocess

        result = subprocess.run(
            ["git", "ls-files", "-co", "--exclude-standard"],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode:
            errors.append("git ls-files failed while checking Docker context")
        else:
            suspicious = [
                line for line in result.stdout.splitlines()
                if pathlib.Path(line).name in {".env", ".env.production", ".env.local"}
                or line.endswith((".pem", ".key", ".p12", ".tfstate"))
            ]
            if suspicious:
                errors.append("Docker context includes local secret-like files: " + ", ".join(suspicious))

    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print("Render preflight OK (offline/keyless; no provider or database calls made).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
