"""Pilot-wide monthly allowance for outbound SerpAPI attempts.

The cap is read from PILOT_SERPAPI_MONTHLY_ATTEMPT_LIMIT. When unset or blank,
no cap is applied and current local behavior is preserved. A non-negative
integer caps every outbound flight-search, booking-lookup and health-probe
attempt across the pilot. The counter is one row per UTC month, updated with a
single conditional SQL statement so concurrent workers and restarts cannot
exceed the configured limit.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import text

from core.env_config import get_env_str
from core.metrics import PILOT_ALLOWANCE_EVENTS

logger = logging.getLogger(__name__)

LIMIT_ENV = "PILOT_SERPAPI_MONTHLY_ATTEMPT_LIMIT"
_schema_ready = False
_schema_lock = threading.Lock()


class PilotAllowanceExceeded(RuntimeError):
    """Raised when the pilot-wide monthly outbound attempt cap is exhausted."""

    def __init__(
        self,
        *,
        operation: str,
        month: str,
        limit: int,
        used: Optional[int],
        reset_at: str,
    ):
        self.operation = operation
        self.month = month
        self.limit = limit
        self.used = limit if used is None else used
        self.reset_at = reset_at
        super().__init__(
            f"Pilot provider allowance reached for {month}: "
            f"{self.used} of {limit} outbound attempts used. "
            f"New provider calls are paused until {reset_at}."
        )

    def public_payload(self) -> dict:
        return {
            "error": "pilot_provider_allowance_exceeded",
            "message": str(self),
            "operation": self.operation,
            "month": self.month,
            "limit": self.limit,
            "attempts_used": self.used,
            "reset_at": self.reset_at,
            "retryable": True,
        }

    def retry_after_seconds(self) -> int:
        try:
            reset = datetime.fromisoformat(self.reset_at)
            if reset.tzinfo is None:
                reset = reset.replace(tzinfo=timezone.utc)
            return max(1, int((reset - datetime.now(timezone.utc)).total_seconds()))
        except Exception:
            return 1


def _configured_limit() -> Optional[int]:
    raw = get_env_str(LIMIT_ENV, "")
    value_text = str(raw or "").strip()
    if not value_text:
        return None
    try:
        value = int(value_text)
    except (TypeError, ValueError):
        logger.error("pilot_allowance_limit_invalid", extra={"env": LIMIT_ENV})
        return 0
    if value < 0:
        logger.error("pilot_allowance_limit_negative", extra={"env": LIMIT_ENV})
        return 0
    return value


def _current_window() -> tuple[str, str]:
    now = datetime.now(timezone.utc)
    month = now.strftime("%Y-%m")
    if now.month == 12:
        reset = datetime(now.year + 1, 1, 1, tzinfo=timezone.utc)
    else:
        reset = datetime(now.year, now.month + 1, 1, tzinfo=timezone.utc)
    return month, reset.isoformat()


def _ensure_schema() -> None:
    global _schema_ready
    if _schema_ready:
        return
    with _schema_lock:
        if _schema_ready:
            return
        from agents.database import init_db

        init_db()
        _schema_ready = True


def _reserve_atomic(month: str, limit: int) -> tuple[bool, Optional[int]]:
    from agents.database import SessionLocal

    session = SessionLocal()
    try:
        if str(getattr(session.get_bind().dialect, "name", "")).lower() == "sqlite":
            session.execute(text("PRAGMA busy_timeout=30000"))
        now = datetime.now(timezone.utc).replace(tzinfo=None).isoformat(sep=" ")
        session.execute(
            text(
                "INSERT INTO pilot_provider_allowance (month, attempts_used, updated_at) "
                "VALUES (:month, 0, :now) "
                "ON CONFLICT (month) DO NOTHING"
            ),
            {"month": month, "now": now},
        )
        result = session.execute(
            text(
                "UPDATE pilot_provider_allowance "
                "SET attempts_used = attempts_used + 1, updated_at = :now "
                "WHERE month = :month AND attempts_used < :limit"
            ),
            {"month": month, "limit": limit, "now": now},
        )
        allowed = result.rowcount == 1
        used = session.execute(
            text("SELECT attempts_used FROM pilot_provider_allowance WHERE month = :month"),
            {"month": month},
        ).scalar_one_or_none()
        session.commit()
        return allowed, int(used) if used is not None else None
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def reserve_pilot_attempt(operation: str) -> None:
    """Reserve one outbound pilot attempt, or raise when the monthly cap is hit."""
    limit = _configured_limit()
    if limit is None:
        PILOT_ALLOWANCE_EVENTS.labels(operation=operation, outcome="unlimited").inc()
        return

    month, reset_at = _current_window()
    _ensure_schema()
    allowed, used = _reserve_atomic(month, limit)
    if allowed:
        PILOT_ALLOWANCE_EVENTS.labels(operation=operation, outcome="allowed").inc()
        return

    PILOT_ALLOWANCE_EVENTS.labels(operation=operation, outcome="denied").inc()
    logger.warning(
        "pilot_allowance_exceeded",
        extra={
            "operation": operation,
            "month": month,
            "limit": limit,
            "attempts_used": used,
        },
    )
    raise PilotAllowanceExceeded(
        operation=operation,
        month=month,
        limit=limit,
        used=used,
        reset_at=reset_at,
    )


async def reserve_pilot_attempt_async(operation: str) -> None:
    await asyncio.to_thread(reserve_pilot_attempt, operation)


def _reset_state_for_tests() -> None:
    global _schema_ready
    _schema_ready = False
