#!/usr/bin/env python3
"""Offline release-input readiness check for the Compose pilot.

This command reads only local files.  It never contacts a registry, provider,
database, Docker daemon, or staging host.  A passing result proves that the
reviewed release manifest matches the exact API env, immutable API image
reference, and staged frontend tree supplied to Compose.  It does not claim
external readiness (TLS, DNS, quotas, image availability, or migrations).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import sys
from pathlib import Path
from typing import Mapping
from urllib.parse import urlparse

try:
    # Works when imported from the repository root (``scripts`` namespace
    # package) and when invoked directly as documented (where Python puts the
    # scripts directory, rather than the repository root, on sys.path).
    from scripts.pilot_preflight import run_preflight
except ModuleNotFoundError as exc:
    if exc.name != "scripts":
        raise
    from pilot_preflight import run_preflight

IMAGE_RE = re.compile(r"^[^@\s]+@sha256:[0-9a-fA-F]{64}$")
SHA_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def dotenv(path: Path) -> dict[str, str]:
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
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key.strip()):
            raise ValueError(f"invalid dotenv key on line {number}")
        values[key.strip()] = value.strip().strip("\"'")
    return values


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tree_sha256(root: Path) -> str:
    """Hash relative names and bytes, so a UI digest is reproducible offline."""
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        relative = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(bytes.fromhex(file_sha256(path)))
    return digest.hexdigest()


def _mode_is_private(path: Path) -> bool:
    return stat.S_IMODE(path.stat().st_mode) & 0o077 == 0


def _compose_gate_is_literal(compose_file: Path) -> bool:
    try:
        text = compose_file.read_text(encoding="utf-8")
    except OSError:
        return False
    match = re.search(r"(?m)^\s+PILOT_RELEASE_GATE:\s*[\"']?1[\"']?\s*$", text)
    return bool(match)


def check(env: Mapping[str, str], manifest_path: Path, compose_file: Path | None = None) -> dict[str, object]:
    errors: list[str] = []
    warnings = [
        "offline only: registry availability, TLS/DNS, provider quota, migrations, and runtime health remain owner evidence",
    ]
    manifest: dict[str, object] = {}
    compose_path = compose_file or Path("deploy/compose.prod.yml")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        errors.append("release manifest must be readable JSON")
    if not isinstance(manifest, dict):
        errors.append("release manifest must be a JSON object")
        manifest = {}

    image = env.get("API_IMAGE", "").strip()
    if not IMAGE_RE.fullmatch(image):
        errors.append("API_IMAGE must be an immutable image reference with @sha256 digest")
    if manifest.get("api_image") != image:
        errors.append("release manifest api_image does not match API_IMAGE")

    if not _compose_gate_is_literal(compose_path):
        errors.append("trusted Compose overlay must set api.environment.PILOT_RELEASE_GATE to literal 1")
    expected_overlay = manifest.get("compose_overlay_sha256")
    if not isinstance(expected_overlay, str) or not SHA_RE.fullmatch(expected_overlay) or not compose_path.is_file() or expected_overlay.lower() != file_sha256(compose_path):
        errors.append("release manifest compose_overlay_sha256 does not match the trusted Compose overlay")

    api_env = Path(env.get("API_ENV_FILE", "").strip())
    if not api_env.is_file():
        errors.append("API_ENV_FILE must point to an existing file")
    else:
        if not _mode_is_private(api_env):
            errors.append("API_ENV_FILE must be mode 600 or stricter")
        expected = manifest.get("api_env_sha256")
        actual = file_sha256(api_env)
        if not isinstance(expected, str) or not SHA_RE.fullmatch(expected) or expected.lower() != actual:
            errors.append("release manifest api_env_sha256 does not match API_ENV_FILE")
        else:
            try:
                api_values = dotenv(api_env)
                merged = dict(env)
                merged.update(api_values)
                merged["PILOT_RELEASE_GATE"] = "1"
                if merged.get("BOOKING_HANDOFF_RESOLVE_ALLOW_LOCAL_DEV_WITHOUT_AUTH", "").strip().lower() in {"1", "true", "yes", "on"}:
                    errors.append("BOOKING_HANDOFF_RESOLVE_ALLOW_LOCAL_DEV_WITHOUT_AUTH must be disabled")
                preflight = run_preflight(merged)
                for message in preflight["errors"]:
                    errors.append(f"API_ENV_FILE preflight: {message}")
            except (OSError, ValueError) as exc:
                errors.append(f"API_ENV_FILE could not be parsed for preflight: {exc}")

    dist = Path(env.get("FRONTEND_DIST_DIR", "").strip())
    if not dist.is_absolute() or not dist.is_dir() or not (dist / "index.html").is_file() or not (dist / "assets").is_dir():
        errors.append("FRONTEND_DIST_DIR must be an absolute built frontend directory")
    else:
        expected = manifest.get("frontend_dist_sha256")
        actual = tree_sha256(dist)
        if not isinstance(expected, str) or not SHA_RE.fullmatch(expected) or expected.lower() != actual:
            errors.append("release manifest frontend_dist_sha256 does not match FRONTEND_DIST_DIR")

    domain = env.get("TRAVEL_DOMAIN", "").strip()
    parsed = urlparse(domain)
    if parsed.scheme != "https" or not parsed.hostname or parsed.path not in {"", "/"} or parsed.query or parsed.fragment or parsed.username or parsed.password:
        errors.append("TRAVEL_DOMAIN must be an https origin")
    frontend_api = manifest.get("frontend_api_base_url")
    if frontend_api not in {"", "same-origin", domain}:
        errors.append("frontend_api_base_url does not match the deployed TRAVEL_DOMAIN")
    if not isinstance(manifest.get("source_commit"), str) or not re.fullmatch(r"[0-9a-fA-F]{40}", str(manifest.get("source_commit", ""))):
        errors.append("release manifest source_commit must be a 40-character commit")
    expected_commit = env.get("EXPECTED_RELEASE_COMMIT", "").strip()
    if not re.fullmatch(r"[0-9a-fA-F]{40}", expected_commit):
        errors.append("EXPECTED_RELEASE_COMMIT must be a 40-character reviewed release commit")
    elif manifest.get("source_commit") != expected_commit:
        errors.append("release manifest source_commit does not match EXPECTED_RELEASE_COMMIT")
    for field in ("reviewed_by", "reviewed_at_utc"):
        value = manifest.get(field)
        if not isinstance(value, str) or not value.strip() or value.startswith("<"):
            errors.append(f"release manifest {field} is required owner evidence")

    for key in ("PILOT_SERPAPI_MONTHLY_ATTEMPT_LIMIT", "PILOT_TRAVELER_MONTHLY_ATTEMPT_LIMIT"):
        raw = env.get(key, "").strip()
        if not raw.isdigit() or int(raw) <= 0:
            errors.append(f"{key} must be a positive integer (readiness cap is required)")
    wide, traveler = env.get("PILOT_SERPAPI_MONTHLY_ATTEMPT_LIMIT", ""), env.get("PILOT_TRAVELER_MONTHLY_ATTEMPT_LIMIT", "")
    if wide.isdigit() and traveler.isdigit() and int(traveler) > int(wide):
        errors.append("PILOT_TRAVELER_MONTHLY_ATTEMPT_LIMIT cannot exceed pilot-wide limit")
    if "PILOT_RELEASE_GATE" in env and env.get("PILOT_RELEASE_GATE", "") != "1":
        errors.append("compose input PILOT_RELEASE_GATE must equal 1 when supplied")
    return {"ok": not errors, "errors": errors, "warnings": warnings}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compose-env", type=Path, required=True)
    parser.add_argument("--release-manifest", type=Path, required=True)
    parser.add_argument("--compose-file", type=Path, default=Path("deploy/compose.prod.yml"))
    args = parser.parse_args(argv)
    try:
        values = dotenv(args.compose_env)
        conflicts = [key for key, value in values.items() if key in os.environ and os.environ[key] != value]
        if conflicts:
            print("ERROR: shell environment conflicts with reviewed Compose env: " + ", ".join(sorted(conflicts)), file=sys.stderr)
            return 1
        result = check(values, args.release_manifest, args.compose_file)
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    for message in result["errors"]:
        print(f"ERROR: {message}", file=sys.stderr)
    for message in result["warnings"]:
        print(f"UNVERIFIED: {message}")
    if result["ok"]:
        print("offline release-input checks passed; no external readiness claimed")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
