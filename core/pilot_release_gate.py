"""Fail-closed pilot cap validation for the canonical production runtime."""

from __future__ import annotations

import os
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
