#tests/test_price_tracker.py

import pytest
from prometheus_client import REGISTRY
from types import SimpleNamespace
import tools.price_tracker as price_tracker
from tools.price_tracker import parse_price_insights, format_price_insights_for_llm


@pytest.mark.asyncio
async def test_watch_poll_uses_cached_price_without_provider_attempts(monkeypatch):
    import tools.airline_api as airline_api
    import tools.booking_handoff as booking_handoff

    def no_provider_call(*_args, **_kwargs):
        raise AssertionError("watch polling must use cached prices")

    monkeypatch.setattr(airline_api, "search_flights", no_provider_call)
    monkeypatch.setattr(booking_handoff, "_get_booking_http_client", no_provider_call)
    monkeypatch.setattr(price_tracker, "get_active_held_bookings", lambda: [{"id": 42}])
    monkeypatch.setattr(
        price_tracker,
        "tracking_context_from_booking",
        lambda _booking: SimpleNamespace(
            booking_id=42, origin="DEL", destination="BOM",
            travel_date="2030-01-05", held_price=5000,
        ),
    )
    cache_reads = []

    def cached_price(origin, destination, travel_date):
        cache_reads.append((origin, destination, travel_date))
        return {"cheapest_price": 6000}

    monkeypatch.setattr(price_tracker, "get_cached_flight_data", cached_price)
    metric_names = ("airline_attempts_per_request_sum", "booking_options_outbound_attempts_total")
    before = tuple(REGISTRY.get_sample_value(name) or 0 for name in metric_names)

    alerts = await price_tracker.check_held_booking_prices()

    after = tuple(REGISTRY.get_sample_value(name) or 0 for name in metric_names)
    assert alerts == []
    assert cache_reads == [("DEL", "BOM", "2030-01-05")]
    assert after == before

def test_price_insights_parsing_and_formatting():
    # 1. Mock the SerpApi JSON response block
    raw_serpapi_response = {
        "price_insights": {
            "price_level": "low",
            "typical_price_range": [5500, 7200],
            "lowest_price": 4200,
            "price_history": [[1670000000, 6000], [1670086400, 4200]]  # Simulates a falling trend
        }
    }
    
    # 2. Test Parsing
    insights = parse_price_insights(raw_serpapi_response)
    
    assert insights is not None
    assert insights.price_level == "low"
    assert insights.typical_low_inr == 5500.0
    assert insights.typical_high_inr == 7200.0
    assert insights.current_price_inr == 4200.0
    assert insights.trend == "falling"
    
    # 3. Test Formatting for the LLM
    formatted_string = format_price_insights_for_llm(insights)
    
    # Assert the required keywords made it into the LLM prompt string
    assert "LOW vs. typical" in formatted_string
    assert "₹5,500–₹7,200" in formatted_string
    assert "falling" in formatted_string
    assert "Recommend booking soon" in formatted_string


@pytest.mark.asyncio
async def test_check_held_booking_prices_expires_legacy_rows_missing_route_fields(monkeypatch):
    async def should_not_run_search_with_booking_token(_token):
        raise AssertionError("search_with_booking_token should not run for invalid legacy rows")

    async def should_not_run_search_flights(**_kwargs):
        raise AssertionError("search_flights should not run for invalid legacy rows")

    expired_calls = []

    def fake_get_active_held_bookings():
        return [
            {
                "id": 999,
                "flight": {
                    # Missing origin/destination/date on purpose (legacy malformed row)
                    "price_inr": 6000,
                    "booking_token": "tok_legacy",
                },
            }
        ]

    def fake_expire_held_booking_for_tracking_invalid_data(booking_id: int, *, reason: str):
        expired_calls.append((booking_id, reason))
        return True

    async def fake_build_booking_handoff_url(**_kwargs):
        return None

    monkeypatch.setattr("tools.airline_api.search_with_booking_token", should_not_run_search_with_booking_token)
    monkeypatch.setattr("tools.airline_api.search_flights", should_not_run_search_flights)
    monkeypatch.setattr("tools.booking_handoff.get_active_held_bookings", fake_get_active_held_bookings)
    monkeypatch.setattr("tools.booking_handoff.expire_held_booking_for_tracking_invalid_data", fake_expire_held_booking_for_tracking_invalid_data)
    monkeypatch.setattr("tools.booking_handoff.build_booking_handoff_url", fake_build_booking_handoff_url)

    alerts = await price_tracker.check_held_booking_prices()

    assert alerts == []
    assert len(expired_calls) == 1
    booking_id, reason = expired_calls[0]
    assert booking_id == 999
    assert "missing_tracking_fields" in reason


def test_cleanup_invalid_held_tracking_rows_expires_startup_legacy_rows(monkeypatch):
    expired_calls = []

    def fake_get_active_held_bookings():
        return [
            {
                "id": 10,
                "flight": {
                    "origin": "DEL",
                    "destination": "BOM",
                    "date": "2026-05-01",
                    "price_inr": 6000,
                },
            },
            {
                "id": 11,
                "flight": {
                    "destination": "BLR",
                    "price_inr": 7000,
                },
            },
        ]

    def fake_expire_held_booking_for_tracking_invalid_data(booking_id: int, *, reason: str, emit_warning: bool = True):
        expired_calls.append((booking_id, reason, emit_warning))
        return True

    monkeypatch.setattr("tools.booking_handoff.get_active_held_bookings", fake_get_active_held_bookings)
    monkeypatch.setattr(
        "tools.booking_handoff.expire_held_booking_for_tracking_invalid_data",
        fake_expire_held_booking_for_tracking_invalid_data,
    )

    summary = price_tracker.cleanup_invalid_held_tracking_rows()

    assert summary["scanned"] == 2
    assert summary["expired"] == 1
    assert summary["expired_booking_ids"] == [11]
    assert expired_calls[0][0] == 11
    assert "startup_missing_tracking_fields" in expired_calls[0][1]
    assert expired_calls[0][2] is False
