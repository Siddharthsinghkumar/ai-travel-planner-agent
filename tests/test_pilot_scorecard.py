import pytest

from scripts.pilot_scorecard import ScorecardError, validate_payload


def payload():
    return {
        "review_date_utc": "2026-12-07",
        "cohort": [
            {"row_id": "C-01", "invite_sent_utc": "2026-12-01", "consent": True, "search_submitted": True, "first_search_date_utc": "2026-12-02", "suitable_provider_open": True, "later_day_return_days_after_first_search": 2},
            {"row_id": "C-02", "invite_sent_utc": "2026-12-02", "consent": True, "search_submitted": True, "first_search_date_utc": "2026-12-02", "suitable_provider_open": False, "later_day_return_days_after_first_search": None},
            {"row_id": "C-03", "invite_sent_utc": "2026-12-03", "consent": False, "search_submitted": False, "first_search_date_utc": None, "suitable_provider_open": False, "later_day_return_days_after_first_search": None},
        ],
        "cost_ledger": [{"window_start_utc": "2026-12-01", "window_end_utc": "2026-12-02", "provider_attempts": 2, "pilot_cap": 5, "llm_mode": "cloud", "actual_cost_usd": "1.25", "evidence_kind": "provider_report"}],
        "checkpoints": [{"day": 5, "reviewed_utc": "2026-12-05", "status": "review"}, {"day": 6, "reviewed_utc": "2026-12-06", "status": "hold"}, {"day": 7, "reviewed_utc": "2026-12-07", "status": "widen"}],
    }


def test_counts_only_consented_real_rows_and_actual_costs():
    result = validate_payload(payload())
    assert result["counts"] == {"invited": 3, "real_submissions": 2, "suitable_provider_opens": 1, "later_day_returns_within_30_days": 1}
    assert result["costs"]["provider_attempts"] == 2
    assert result["costs"]["actual_cost_usd"] == "1.25"
    assert [item["day"] for item in result["checkpoints"]] == [5, 6, 7]


@pytest.mark.parametrize("mutator", [
    lambda value: value["cohort"].append(dict(value["cohort"][0])),
    lambda value: value["cohort"][0].update({"query": "DEL to BOM"}),
    lambda value: value["cohort"][0].update({"invite_sent_utc": "not-a-date"}),
    lambda value: value["cost_ledger"][0].update({"actual_cost_usd": "0.001"}),
    lambda value: value["cost_ledger"][0].update({"actual_cost_usd": "1.00", "evidence_kind": "none"}),
])
def test_rejects_duplicate_sensitive_invalid_or_unproven_cost_records(mutator):
    value = payload()
    mutator(value)
    with pytest.raises(ScorecardError):
        validate_payload(value)


def test_rejects_revenue_and_unknown_non_data_fields():
    value = payload()
    value["revenue"] = 0
    with pytest.raises(ScorecardError):
        validate_payload(value)


def test_missing_actual_cost_is_unknown_not_zero():
    value = payload()
    value["cost_ledger"][0].pop("actual_cost_usd")
    assert validate_payload(value)["costs"]["actual_cost_usd"] is None


@pytest.mark.parametrize("offset", [0, 31, 6])
def test_return_must_be_later_than_first_search_within_review_window(offset):
    value = payload()
    value["cohort"][0]["later_day_return_days_after_first_search"] = offset
    with pytest.raises(ScorecardError):
        validate_payload(value)
