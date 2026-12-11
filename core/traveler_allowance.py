"""Atomic pilot-wide plus invited-traveler monthly provider allowance."""

from __future__ import annotations

import asyncio
import logging
import threading
from datetime import datetime, timezone
from typing import Optional
from sqlalchemy import text

from agents.database import SessionLocal, init_db
from core.env_config import get_env_str
from core.metrics import PILOT_ALLOWANCE_EVENTS
from core.pilot_allowance import PilotAllowanceExceeded, reserve_pilot_attempt
from core.request_context import get_principal_id

logger = logging.getLogger(__name__)
TRAVELER_LIMIT_ENV = "PILOT_TRAVELER_MONTHLY_ATTEMPT_LIMIT"
PILOT_LIMIT_ENV = "PILOT_SERPAPI_MONTHLY_ATTEMPT_LIMIT"
_schema_ready = False
_schema_lock = threading.Lock()


class TravelerAllowanceExceeded(RuntimeError):
    def __init__(
        self,
        *,
        principal_id: str,
        operation: str,
        month: str,
        limit: int,
        used: int,
        reset_at: str,
    ):
        self.principal_id, self.operation = principal_id, operation
        self.month, self.limit, self.used, self.reset_at = month, limit, used, reset_at
        super().__init__(
            f"Traveler allowance reached for {month}: {used} of {limit}; reset {reset_at}."
        )

    def public_payload(self) -> dict:
        return {
            "error": "traveler_provider_allowance_exceeded",
            "message": str(self),
            "operation": self.operation,
            "month": self.month,
            "limit": self.limit,
            "attempts_used": self.used,
            "reset_at": self.reset_at,
            "retryable": True,
        }

    def retry_after_seconds(self) -> int:
        reset = datetime.fromisoformat(self.reset_at)
        if reset.tzinfo is None:
            reset = reset.replace(tzinfo=timezone.utc)
        return max(1, int((reset - datetime.now(timezone.utc)).total_seconds()))


def _limit(name: str) -> Optional[int]:
    raw = str(get_env_str(name, "") or "").strip()
    if not raw:
        return None
    try:
        return max(0, int(raw))
    except ValueError:
        logger.error("allowance_limit_invalid", extra={"env": name})
        return 0


def _window():
    now = datetime.now(timezone.utc)
    reset = datetime(
        now.year + (now.month == 12),
        1 if now.month == 12 else now.month + 1,
        1,
        tzinfo=timezone.utc,
    )
    return now.strftime("%Y-%m"), reset.isoformat()


def _reserve_both(principal_id, month, pilot_limit, traveler_limit):
    session = SessionLocal()
    try:
        if session.get_bind().dialect.name == "sqlite":
            session.execute(text("PRAGMA busy_timeout=30000"))
        now = datetime.now(timezone.utc)
        if pilot_limit is not None:
            session.execute(
                text(
                    "INSERT INTO pilot_provider_allowance (month, attempts_used, updated_at) VALUES (:m,0,:n) ON CONFLICT (month) DO NOTHING"
                ),
                {"m": month, "n": now},
            )
        session.execute(
            text(
                "INSERT INTO traveler_provider_allowance (principal_id, month, attempts_used, updated_at) VALUES (:p,:m,0,:n) ON CONFLICT (principal_id,month) DO NOTHING"
            ),
            {"p": principal_id, "m": month, "n": now},
        )
        if pilot_limit is not None:
            result = session.execute(
                text(
                    "UPDATE pilot_provider_allowance SET attempts_used=attempts_used+1,updated_at=:n WHERE month=:m AND attempts_used<:l"
                ),
                {"m": month, "l": pilot_limit, "n": now},
            )
            if result.rowcount != 1:
                used = session.execute(
                    text(
                        "SELECT attempts_used FROM pilot_provider_allowance WHERE month=:m"
                    ),
                    {"m": month},
                ).scalar_one()
                session.rollback()
                return False, "pilot", int(used), 0
        result = session.execute(
            text(
                "UPDATE traveler_provider_allowance SET attempts_used=attempts_used+1,updated_at=:n WHERE principal_id=:p AND month=:m AND attempts_used<:l"
            ),
            {"p": principal_id, "m": month, "l": traveler_limit, "n": now},
        )
        if result.rowcount != 1:
            used = session.execute(
                text(
                    "SELECT attempts_used FROM traveler_provider_allowance WHERE principal_id=:p AND month=:m"
                ),
                {"p": principal_id, "m": month},
            ).scalar_one()
            session.rollback()
            return False, "traveler", 0, int(used)
        pilot_used = (
            0
            if pilot_limit is None
            else int(
                session.execute(
                    text(
                        "SELECT attempts_used FROM pilot_provider_allowance WHERE month=:m"
                    ),
                    {"m": month},
                ).scalar_one()
            )
        )
        traveler_used = int(
            session.execute(
                text(
                    "SELECT attempts_used FROM traveler_provider_allowance WHERE principal_id=:p AND month=:m"
                ),
                {"p": principal_id, "m": month},
            ).scalar_one()
        )
        session.commit()
        return True, "", pilot_used, traveler_used
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def reserve_provider_attempt(operation: str) -> None:
    principal = str(get_principal_id() or "").strip()
    traveler_limit = _limit(TRAVELER_LIMIT_ENV)
    if not principal or traveler_limit is None:
        reserve_pilot_attempt(operation)
        return
    global _schema_ready
    if not _schema_ready:
        with _schema_lock:
            if not _schema_ready:
                init_db()
                _schema_ready = True
    pilot_limit = _limit(PILOT_LIMIT_ENV)
    month, reset_at = _window()
    allowed, denied, pilot_used, traveler_used = _reserve_both(
        principal, month, pilot_limit, traveler_limit
    )
    PILOT_ALLOWANCE_EVENTS.labels(
        operation=operation,
        outcome="allowed" if allowed else "denied",
    ).inc()
    if allowed:
        return
    if denied == "pilot":
        raise PilotAllowanceExceeded(
            operation=operation,
            month=month,
            limit=pilot_limit or 0,
            used=pilot_used,
            reset_at=reset_at,
        )
    raise TravelerAllowanceExceeded(
        principal_id=principal,
        operation=operation,
        month=month,
        limit=traveler_limit,
        used=traveler_used,
        reset_at=reset_at,
    )


async def reserve_provider_attempt_async(operation: str) -> None:
    await asyncio.to_thread(reserve_provider_attempt, operation)
