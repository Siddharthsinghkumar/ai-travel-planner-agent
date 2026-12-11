"""Anonymous, daily pilot analytics.

Only fixed event names and UTC day buckets are stored. Queries, bearer tokens,
booking URLs and traveler identifiers never enter this table.
"""

from __future__ import annotations

import logging
import threading
from datetime import date, datetime, timezone
from typing import Optional

from sqlalchemy import text

logger = logging.getLogger(__name__)

FRONTEND_EVENTS = frozenset({"visit", "search_submitted", "useful_result", "provider_open"})
SERVER_EVENTS = frozenset({"search_submitted", "useful_result", "provider_open", "return_visit"})
VISIT_COOKIE = "levasion_last_visit_day"

_schema_ready = False
_schema_lock = threading.Lock()


def _today_utc() -> str:
    return datetime.now(timezone.utc).date().isoformat()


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


def _increment(event: str, day: str) -> None:
    from agents.database import SessionLocal

    session = SessionLocal()
    try:
        if str(getattr(session.get_bind().dialect, "name", "")).lower() == "sqlite":
            session.execute(text("PRAGMA busy_timeout=30000"))
        now = datetime.now(timezone.utc).replace(tzinfo=None).isoformat(sep=" ")
        session.execute(
            text(
                "INSERT INTO pilot_analytics_daily (event_day, event_name, count, updated_at) "
                "VALUES (:day, :event, 1, :now) "
                "ON CONFLICT (event_day, event_name) "
                "DO UPDATE SET count = pilot_analytics_daily.count + 1, updated_at = :now"
            ),
            {"day": day, "event": event, "now": now},
        )
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def record_event(event: str, day: Optional[str] = None) -> None:
    if event not in SERVER_EVENTS:
        raise ValueError(f"unsupported pilot analytics event: {event}")
    _ensure_schema()
    _increment(event, day or _today_utc())


def record_visit(cookie_day: Optional[str], *, today: Optional[str] = None) -> tuple[bool, str]:
    """Record a return visit if the browser's last-visit date is earlier than today."""
    today_value = today or _today_utc()
    is_return = False
    if cookie_day:
        try:
            is_return = date.fromisoformat(cookie_day) < date.fromisoformat(today_value)
        except ValueError:
            is_return = False
    if is_return:
        record_event("return_visit", today_value)
    return is_return, today_value


def snapshot_counts(day: Optional[str] = None) -> dict[str, int]:
    _ensure_schema()
    from agents.database import SessionLocal

    day_value = day or _today_utc()
    counts = {event: 0 for event in SERVER_EVENTS}
    session = SessionLocal()
    try:
        rows = session.execute(
            text("SELECT event_name, count FROM pilot_analytics_daily WHERE event_day = :day"),
            {"day": day_value},
        ).all()
        for event_name, count in rows:
            if event_name in counts:
                counts[event_name] = int(count or 0)
    finally:
        session.close()
    return counts


def reset_for_tests() -> None:
    _ensure_schema()
    from agents.database import SessionLocal

    session = SessionLocal()
    try:
        session.execute(text("DELETE FROM pilot_analytics_daily"))
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def _reset_state_for_tests() -> None:
    global _schema_ready
    _schema_ready = False
