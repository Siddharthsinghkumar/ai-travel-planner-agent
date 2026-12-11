"""Local FastAPI harness for the order 4 browser proof.

Runs the real app, auth dependency and /booking/handoff/resolve route. Only the
provider resolver is replaced with a fixture, so the check makes no external calls.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

os.environ["TESTING"] = "1"
os.environ["AUTH_DISABLE"] = "0"
os.environ["PLANNER_PREWARM"] = "0"
os.environ["LLM_MODE"] = "ollama_only"
os.environ["USE_CLOUD_LLM"] = "0"
os.environ.setdefault("ALLOWED_ORIGINS", "http://127.0.0.1:5174")
os.environ.setdefault("AUTH_BEARER_TOKENS", "invited_traveler:fake-pilot-invite-token-not-real")

import uvicorn

import tools.booking_handoff as booking_handoff


def _fixture_handoff(*, flight: dict, **_kwargs):
    slug = str(flight.get("flight_no") or "unknown").strip().lower().replace(" ", "-")
    return {
        "status": "booking_ready",
        "reason": "resolved_booking_token",
        "source": "fixture_provider",
        "url": f"https://book.example.test/{slug}",
        "booking_exit_quality": "booking_ready",
        "provider": "Synthetic Air",
    }


async def _fake_build_booking_handoff_url(**kwargs):
    return _fixture_handoff(**kwargs)


async def _forbidden_provider(*_args, **_kwargs):
    raise RuntimeError("provider lookup is stubbed for this test")


booking_handoff.build_booking_handoff_url = _fake_build_booking_handoff_url
booking_handoff.resolve_booking_token_with_details = _forbidden_provider
booking_handoff.patch_booking_handoff_url = lambda *_args, **_kwargs: None
booking_handoff.get_persisted_handoff_url_for_flight = lambda *_args, **_kwargs: None

from api.app import app  # noqa: E402 — imported after the provider stub is installed


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8010, log_level="warning")
