"""Fail-closed pilot cap validation for the canonical production runtime."""

from __future__ import annotations

import os
import json
from typing import Mapping


PILOT_LIMIT_ENV = "PILOT_SERPAPI_MONTHLY_ATTEMPT_LIMIT"
TRAVELER_LIMIT_ENV = "PILOT_TRAVELER_MONTHLY_ATTEMPT_LIMIT"


def _positive_limit(env: Mapping[str, str], name: str) -> int | None:
    raw = str(env.get(name, "") or "").strip()
    if not raw:
        return None
    try:
        value = int(raw, 10)
    except ValueError:
        return None
    return value if value > 0 else None


def validate_production_pilot_caps(env: Mapping[str, str] | None = None) -> None:
    """Raise before serving traffic when production pilot caps are unsafe."""
    values = os.environ if env is None else env
    errors: list[str] = []
    pilot_limit = _positive_limit(values, PILOT_LIMIT_ENV)
    traveler_limit = _positive_limit(values, TRAVELER_LIMIT_ENV)
    if pilot_limit is None:
        errors.append(f"{PILOT_LIMIT_ENV} must be a positive integer")
    if traveler_limit is None:
        errors.append(f"{TRAVELER_LIMIT_ENV} must be a positive integer")
    if pilot_limit is not None and traveler_limit is not None and traveler_limit > pilot_limit:
        errors.append(f"{TRAVELER_LIMIT_ENV} cannot exceed {PILOT_LIMIT_ENV}")
    if errors:
        raise RuntimeError("production pilot release gate failed: " + "; ".join(errors))


def validate_single_origin_pilot_auth(env: Mapping[str, str] | None = None) -> None:
    """Require at least one real invite/token for the public Render pilot.

    Local Compose and test runtimes retain their existing auth contracts; this
    guard is called only when the single-origin frontend is explicitly enabled.
    """
    values = os.environ if env is None else env
    csv_tokens = str(values.get("AUTH_BEARER_TOKENS", "") or "").strip()
    json_tokens = str(values.get("AUTH_BEARER_TOKENS_JSON", "") or "").strip()
    single_token = str(values.get("AUTH_TOKEN", "") or "").strip()
    valid_csv = any(
        ":" in item
        and item.split(":", 1)[0].strip()
        and ":" not in item.split(":", 1)[1]
        and item.split(":", 1)[1].strip()
        for item in csv_tokens.split(",")
    )
    valid_json = False
    if json_tokens:
        try:
            parsed = json.loads(json_tokens)
            valid_json = isinstance(parsed, dict) and any(
                isinstance(key, str)
                and isinstance(token, str)
                and key.strip()
                and token.strip()
                for key, token in parsed.items()
            )
        except (TypeError, ValueError):
            valid_json = False
    if not (valid_csv or valid_json or single_token):
        raise RuntimeError(
            "single-origin pilot release gate requires AUTH_BEARER_TOKENS, "
            "AUTH_BEARER_TOKENS_JSON, or AUTH_TOKEN"
        )
