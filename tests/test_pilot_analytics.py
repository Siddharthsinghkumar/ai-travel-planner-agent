from datetime import datetime, timedelta, timezone

import core.pilot_analytics as pilot_analytics
from api.app import app
from core.rate_limiter import SlidingWindowRateLimiter


def _today() -> str:
    return datetime.now(timezone.utc).date().isoformat()


def _yesterday() -> str:
    return (datetime.now(timezone.utc).date() - timedelta(days=1)).isoformat()


def test_daily_event_counts_and_return_visit(pilot_allowance_db):
    pilot_analytics._reset_state_for_tests()
    pilot_analytics.reset_for_tests()
    day = "2026-12-10"

    pilot_analytics.record_event("search_submitted", day=day)
    pilot_analytics.record_event("search_submitted", day=day)
    pilot_analytics.record_event("useful_result", day=day)
    pilot_analytics.record_event("provider_open", day=day)

    is_return, returned_day = pilot_analytics.record_visit("2026-12-09", today=day)
    assert is_return is True
    assert returned_day == day

    is_return_again, _ = pilot_analytics.record_visit(day, today=day)
    assert is_return_again is False

    is_first_visit, _ = pilot_analytics.record_visit(None, today=day)
    assert is_first_visit is False

    counts = pilot_analytics.snapshot_counts(day)
    assert counts["search_submitted"] == 2
    assert counts["useful_result"] == 1
    assert counts["provider_open"] == 1
    assert counts["return_visit"] == 1


def test_event_endpoint_rejects_extra_fields_and_counts(client, pilot_allowance_db):
    pilot_analytics._reset_state_for_tests()
    pilot_analytics.reset_for_tests()
    today = _today()

    rejected = client.post(
        "/analytics/event",
        json={"event": "search_submitted", "query": "DEL to FCO secret"},
    )
    assert rejected.status_code == 422
    assert pilot_analytics.snapshot_counts(today)["search_submitted"] == 0

    accepted = client.post("/analytics/event", json={"event": "search_submitted"})
    assert accepted.status_code == 204
    assert pilot_analytics.snapshot_counts(today)["search_submitted"] == 1


def test_visit_cookie_records_return_only_on_later_day(client, pilot_allowance_db):
    pilot_analytics._reset_state_for_tests()
    pilot_analytics.reset_for_tests()
    today = _today()

    client.cookies.set(pilot_analytics.VISIT_COOKIE, _yesterday())
    first = client.post("/analytics/event", json={"event": "visit"})
    assert first.status_code == 204
    assert pilot_analytics.snapshot_counts(today)["return_visit"] == 1

    second = client.post("/analytics/event", json={"event": "visit"})
    assert second.status_code == 204
    assert pilot_analytics.snapshot_counts(today)["return_visit"] == 1


def test_event_endpoint_has_process_global_admission_cap(client, pilot_allowance_db, monkeypatch):
    pilot_analytics._reset_state_for_tests()
    pilot_analytics.reset_for_tests()
    app.state.analytics_rate_limiter = SlidingWindowRateLimiter(max_keys=100, sensitive=True)
    monkeypatch.setenv("ANALYTICS_RATE_LIMIT_PER_WINDOW", "1")
    today = _today()

    accepted = client.post("/analytics/event", json={"event": "search_submitted"})
    rejected = client.post("/analytics/event", json={"event": "search_submitted"})

    assert accepted.status_code == 204
    assert rejected.status_code == 429
    assert rejected.headers["Retry-After"]
    assert pilot_analytics.snapshot_counts(today)["search_submitted"] == 1


def test_event_endpoint_reports_persistence_failure(client, pilot_allowance_db, monkeypatch):
    app.state.analytics_rate_limiter = SlidingWindowRateLimiter(max_keys=100, sensitive=True)

    def fail(*_args, **_kwargs):
        raise RuntimeError("database unavailable")

    monkeypatch.setattr(pilot_analytics, "record_event", fail)
    response = client.post("/analytics/event", json={"event": "search_submitted"})

    assert response.status_code == 503
    assert response.json()["detail"] == "Analytics persistence is temporarily unavailable."
