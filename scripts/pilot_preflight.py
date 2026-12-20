#!/usr/bin/env python3
"""Local-only staging pilot configuration preflight.

This module deliberately does not contact a provider, LLM, database, registry,
or staging host.  It checks configuration shape and local release artifacts;
live quota, TLS, DNS, and provider handoff remain external evidence.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path
from typing import Mapping
from urllib.parse import urlparse


LIMITS = (
    "PILOT_SERPAPI_MONTHLY_ATTEMPT_LIMIT",
    "PILOT_TRAVELER_MONTHLY_ATTEMPT_LIMIT",
)
_TRUTHY = {"1", "true", "yes", "on", "y"}


def load_env_file(path: Path) -> dict[str, str]:
    """Read a small dotenv file without expanding or logging its values."""
    values: dict[str, str] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            raise ValueError(f"invalid dotenv entry on line {number}")
        key, value = line.split("=", 1)
        key = key.strip()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            raise ValueError(f"invalid dotenv key on line {number}")
        values[key] = value.strip().strip("\"'")
    return values


def _positive_limit(env: Mapping[str, str], name: str, errors: list[str]) -> int | None:
    raw = env.get(name, "").strip()
    if not raw:
        errors.append(f"{name} is required")
        return None
    try:
        value = int(raw, 10)
    except ValueError:
        errors.append(f"{name} must be a positive integer")
        return None
    if value <= 0:
        errors.append(f"{name} must be a positive integer")
        return None
    return value


def run_preflight(env: Mapping[str, str] | None = None) -> dict[str, object]:
    """Return safe diagnostics; values and parsed secrets are never included."""
    values = dict(os.environ if env is None else env)
    errors: list[str] = []
    warnings: list[str] = []
    external: list[str] = [
        "provider quota and billing ceiling require owner/provider evidence; not verified",
        "TLS, DNS, ingress, and browser provider landing require staging evidence; not verified",
    ]

    database_url = values.get("DATABASE_URL", "").strip()
    if not database_url:
        errors.append("DATABASE_URL is required")
    else:
        try:
            parsed = urlparse(database_url)
            valid_database_url = (
                parsed.scheme in {"postgres", "postgresql"}
                and bool(parsed.hostname)
                and bool(parsed.username)
            )
            password = parsed.password
        except ValueError:
            valid_database_url = False
            password = None
        if not valid_database_url:
            errors.append("DATABASE_URL must be a PostgreSQL URL with a host and username")
        elif not password or password.upper() in {"CHANGE_ME", "PASSWORD"}:
            errors.append("DATABASE_URL must contain an injected password")

    admin_token = values.get("ADMIN_TOKEN", "").strip()
    if len(admin_token) < 32:
        errors.append("ADMIN_TOKEN is required and must be at least 32 characters")
    for name in ("AUTH_DISABLE", "AUTH_DISABLE_ADMIN"):
        if values.get(name, "").strip().lower() in _TRUTHY:
            errors.append(f"{name} must be disabled for staging")
    if values.get("TESTING", "").strip().lower() in _TRUTHY:
        errors.append("TESTING must not be enabled for staging")

    bearer = values.get("AUTH_BEARER_TOKENS", "").strip()
    if not bearer:
        errors.append("AUTH_BEARER_TOKENS is required for pilot invites")
    else:
        for item in bearer.split(","):
            if ":" not in item:
                errors.append("AUTH_BEARER_TOKENS contains an invalid principal/token entry")
                continue
            principal, token = item.split(":", 1)
            if not principal.strip() or len(token.strip()) < 16:
                errors.append("AUTH_BEARER_TOKENS contains an empty or weak entry")

    wide = _positive_limit(values, LIMITS[0], errors)
    traveler = _positive_limit(values, LIMITS[1], errors)
    if wide is not None and traveler is not None and traveler > wide:
        errors.append("PILOT_TRAVELER_MONTHLY_ATTEMPT_LIMIT cannot exceed pilot-wide limit")

    if not any(
        (key.startswith("SERPAPI_KEY_") or key == "SERPAPI_API_KEY") and value.strip()
        for key, value in values.items()
    ):
        errors.append("at least one SERPAPI_KEY_n or SERPAPI_API_KEY is required for the pilot")
    if values.get("ENFORCE_SECRET_ENV_VALIDATION", "").strip() != "1":
        errors.append("ENFORCE_SECRET_ENV_VALIDATION must equal 1")
    if values.get("PILOT_ANALYTICS_COOKIE_SECURE", "").strip() != "1":
        errors.append("PILOT_ANALYTICS_COOKIE_SECURE must equal 1 for HTTPS staging")
    api_image = values.get("API_IMAGE", "").strip()
    if not re.fullmatch(r"[^@\s]+@sha256:[0-9a-fA-F]{64}", api_image):
        errors.append("API_IMAGE must be an immutable image reference with @sha256 digest")
    domain = values.get("TRAVEL_DOMAIN", "").strip()
    try:
        parsed_domain = urlparse(domain)
        valid_domain = (
            parsed_domain.scheme == "https"
            and bool(parsed_domain.hostname)
            and parsed_domain.path in {"", "/"}
            and not parsed_domain.username
            and not parsed_domain.password
            and not parsed_domain.query
            and not parsed_domain.fragment
        )
    except ValueError:
        valid_domain = False
    if not valid_domain:
        errors.append("TRAVEL_DOMAIN must be an https origin")
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", values.get("TLS_ACME_EMAIL", "").strip()):
        errors.append("TLS_ACME_EMAIL must be present as an email address")
    for name in ("API_ENV_FILE", "POSTGRES_PASSWORD_FILE"):
        raw_path = values.get(name, "").strip()
        if not raw_path:
            errors.append(f"{name} is required")
        elif not Path(raw_path).is_file():
            errors.append(f"{name} must point to an existing file")
    mode = values.get("LLM_MODE", "ollama_first").strip().lower()
    if mode not in {"ollama_only", "cloud_only", "cloud_first", "ollama_first"}:
        errors.append("LLM_MODE must be ollama_only, cloud_only, cloud_first or ollama_first")
    if mode in {"cloud_only", "cloud_first", "ollama_first"} and not any(
        values.get(key, "").strip()
        for key in ("OPENAI_KEY_1", "OPENAI_API_KEY", "GEMINI_KEY_1", "NIM_KEY_1", "GROQ_KEY_1")
    ) and mode != "ollama_first":
        errors.append("cloud-enabled LLM_MODE requires at least one numbered provider key or OPENAI_API_KEY")

    frontend_dist = values.get("FRONTEND_DIST_DIR", "").strip()
    if not frontend_dist:
        errors.append("FRONTEND_DIST_DIR is required")
    else:
        dist = Path(frontend_dist)
        if not dist.is_absolute():
            errors.append("FRONTEND_DIST_DIR must be an absolute path")
        elif not dist.is_dir() or not (dist / "index.html").is_file() or not any((dist / "assets").glob("*")):
            errors.append("FRONTEND_DIST_DIR must contain index.html and built assets")
        else:
            external.append("frontend directory contents are present locally; deployed frontend identity requires release evidence")

    return {"ok": not errors, "errors": errors, "warnings": warnings, "external_evidence": external}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, help="optional dotenv fixture (environment overrides it)")
    args = parser.parse_args(argv)
    env: dict[str, str] = {}
    if args.env_file:
        try:
            env.update(load_env_file(args.env_file))
        except (OSError, ValueError) as exc:
            print(f"preflight failed: {exc}", file=sys.stderr)
            return 2
    env.update(os.environ)
    result = run_preflight(env)
    for message in result["errors"]:
        print(f"ERROR: {message}", file=sys.stderr)
    for message in result["external_evidence"]:
        print(f"UNVERIFIED: {message}")
    if result["ok"]:
        print("pilot preflight passed local checks")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
