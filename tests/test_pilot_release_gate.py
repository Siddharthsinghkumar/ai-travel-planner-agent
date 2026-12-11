from __future__ import annotations

import pytest

from core.pilot_release_gate import validate_production_pilot_caps


def test_valid_positive_caps_pass() -> None:
    validate_production_pilot_caps(
        {
            "PILOT_SERPAPI_MONTHLY_ATTEMPT_LIMIT": "100",
            "PILOT_TRAVELER_MONTHLY_ATTEMPT_LIMIT": "5",
        }
    )


@pytest.mark.parametrize(
    "pilot, traveler",
    [(None, "5"), ("100", None), ("", "5"), ("0", "5"), ("100", "0"), ("nope", "5")],
)
def test_missing_nonpositive_or_malformed_caps_fail(pilot: str | None, traveler: str | None) -> None:
    env = {
        "PILOT_SERPAPI_MONTHLY_ATTEMPT_LIMIT": pilot or "",
        "PILOT_TRAVELER_MONTHLY_ATTEMPT_LIMIT": traveler or "",
    }
    with pytest.raises(RuntimeError, match="production pilot release gate failed"):
        validate_production_pilot_caps(env)


def test_traveler_cap_cannot_exceed_pilot_cap() -> None:
    with pytest.raises(RuntimeError, match="cannot exceed"):
        validate_production_pilot_caps(
            {
                "PILOT_SERPAPI_MONTHLY_ATTEMPT_LIMIT": "5",
                "PILOT_TRAVELER_MONTHLY_ATTEMPT_LIMIT": "6",
            }
        )
