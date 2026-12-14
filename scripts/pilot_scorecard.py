#!/usr/bin/env python3
"""Build a privacy-safe offline pilot scorecard from owner-maintained records.

This is deliberately not connected to analytics, providers, billing, or the
application database. It counts only anonymous, manually reviewed rows and
accepts actual cost evidence labels; it never estimates revenue or invents
simulated activity.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any


ROW_ID_RE = re.compile(r"^C-[0-9]{2,}$")
LLM_MODES = {"local", "cloud", "unknown"}
EVIDENCE_KINDS = {"none", "provider_report", "provider_invoice", "cloud_invoice"}
CHECKPOINT_STATUSES = {"review", "hold", "widen", "stop"}
COHORT_FIELDS = {
    "row_id",
    "invite_sent_utc",
    "consent",
    "search_submitted",
    "suitable_provider_open",
    "first_search_date_utc",
    "later_day_return_days_after_first_search",
}
COST_FIELDS = {
    "window_start_utc",
    "window_end_utc",
    "provider_attempts",
    "pilot_cap",
    "llm_mode",
    "actual_cost_usd",
    "evidence_kind",
}
CHECKPOINT_FIELDS = {"day", "reviewed_utc", "status"}
FORBIDDEN_FIELD_WORDS = {
    "query",
    "itinerary",
    "route",
    "email",
    "phone",
    "name",
    "identity",
    "token",
    "url",
    "revenue",
    "booking",
}


class ScorecardError(ValueError):
    """Raised for invalid or privacy-unsafe scorecard input."""


def _reject_sensitive_fields(value: Any, path: str = "record") -> None:
    if isinstance(value, dict):
        for key, nested in value.items():
            lowered = str(key).lower()
            if any(word in lowered for word in FORBIDDEN_FIELD_WORDS):
                raise ScorecardError(f"{path} contains prohibited field {key!r}")
            _reject_sensitive_fields(nested, f"{path}.{key}")
    elif isinstance(value, list):
        for index, nested in enumerate(value):
            _reject_sensitive_fields(nested, f"{path}[{index}]")


def _date_value(raw: Any, field: str) -> date:
    if not isinstance(raw, str):
        raise ScorecardError(f"{field} must be an ISO-8601 UTC date or timestamp")
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw):
        try:
            return date.fromisoformat(raw)
        except ValueError as exc:
            raise ScorecardError(f"{field} is not a valid ISO-8601 date") from exc
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError as exc:
        try:
            return date.fromisoformat(raw)
        except ValueError:
            raise ScorecardError(f"{field} is not a valid ISO-8601 date") from exc
    if parsed.tzinfo is None:
        raise ScorecardError(f"{field} timestamp must include a UTC offset")
    return parsed.astimezone(timezone.utc).date()


def _bool(value: Any, field: str) -> bool:
    if type(value) is not bool:
        raise ScorecardError(f"{field} must be boolean")
    return value


def _nonnegative_int(value: Any, field: str) -> int:
    if type(value) is not int or value < 0:
        raise ScorecardError(f"{field} must be a non-negative integer")
    return value


def _actual_cost(value: Any, field: str) -> str:
    if value is None:
        return "0.00"
    if isinstance(value, bool):
        raise ScorecardError(f"{field} must be a non-negative actual USD amount")
    try:
        amount = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise ScorecardError(f"{field} must be a non-negative actual USD amount") from exc
    if not amount.is_finite() or amount < 0 or amount.as_tuple().exponent < -2:
        raise ScorecardError(f"{field} must be a non-negative USD amount with at most 2 decimals")
    return f"{amount:.2f}"


def validate_payload(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ScorecardError("scorecard must be a JSON object")
    _reject_sensitive_fields(payload)
    allowed = {"review_date_utc", "cohort", "cost_ledger", "checkpoints"}
    unknown = set(payload) - allowed
    if unknown:
        raise ScorecardError(f"unsupported top-level fields: {sorted(unknown)}")
    review_day = _date_value(payload.get("review_date_utc"), "review_date_utc")

    cohort = payload.get("cohort")
    costs = payload.get("cost_ledger", [])
    checkpoints = payload.get("checkpoints", [])
    if not isinstance(cohort, list) or not cohort:
        raise ScorecardError("cohort must be a non-empty list")
    if not isinstance(costs, list) or not isinstance(checkpoints, list):
        raise ScorecardError("cost_ledger and checkpoints must be lists")

    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, row in enumerate(cohort):
        if not isinstance(row, dict):
            raise ScorecardError(f"cohort[{index}] must be an object")
        unknown_row = set(row) - COHORT_FIELDS
        if unknown_row:
            raise ScorecardError(f"cohort[{index}] has unsupported fields: {sorted(unknown_row)}")
        row_id = row.get("row_id")
        if not isinstance(row_id, str) or not ROW_ID_RE.fullmatch(row_id):
            raise ScorecardError(f"cohort[{index}].row_id must match C-##")
        if row_id in seen:
            raise ScorecardError(f"duplicate cohort row_id: {row_id}")
        seen.add(row_id)
        invited = _date_value(row.get("invite_sent_utc"), f"cohort[{index}].invite_sent_utc")
        if invited > review_day:
            raise ScorecardError(f"cohort[{index}].invite_sent_utc is after review_date_utc")
        normalized = {"row_id": row_id, "invite_sent_utc": invited.isoformat()}
        for field in COHORT_FIELDS - {"row_id", "invite_sent_utc"}:
            if field == "first_search_date_utc":
                value = row.get(field)
                normalized[field] = None if value is None else _date_value(value, f"cohort[{index}].{field}").isoformat()
            elif field == "later_day_return_days_after_first_search":
                value = row.get(field)
                if value is not None and (type(value) is not int or not 1 <= value <= 30):
                    raise ScorecardError(f"cohort[{index}].{field} must be null or an integer from 1 to 30")
                normalized[field] = value
            else:
                normalized[field] = _bool(row.get(field), f"cohort[{index}].{field}")
        rows.append(normalized)

    normalized_costs: list[dict[str, Any]] = []
    total_actual = Decimal("0")
    has_actual_cost = False
    for index, record in enumerate(costs):
        if not isinstance(record, dict):
            raise ScorecardError(f"cost_ledger[{index}] must be an object")
        unknown_cost = set(record) - COST_FIELDS
        if unknown_cost:
            raise ScorecardError(f"cost_ledger[{index}] has unsupported fields: {sorted(unknown_cost)}")
        start = _date_value(record.get("window_start_utc"), f"cost_ledger[{index}].window_start_utc")
        end = _date_value(record.get("window_end_utc"), f"cost_ledger[{index}].window_end_utc")
        if start >= end or end > review_day:
            raise ScorecardError(f"cost_ledger[{index}] has an invalid review window")
        attempts = _nonnegative_int(record.get("provider_attempts"), f"cost_ledger[{index}].provider_attempts")
        cap = record.get("pilot_cap")
        if cap is not None:
            cap = _nonnegative_int(cap, f"cost_ledger[{index}].pilot_cap")
            if attempts > cap:
                raise ScorecardError(f"cost_ledger[{index}] exceeds pilot_cap")
        mode = record.get("llm_mode")
        if mode not in LLM_MODES:
            raise ScorecardError(f"cost_ledger[{index}].llm_mode must be local, cloud, or unknown")
        evidence = record.get("evidence_kind", "none")
        if evidence not in EVIDENCE_KINDS:
            raise ScorecardError(f"cost_ledger[{index}].evidence_kind is invalid")
        actual = None
        if "actual_cost_usd" in record and record["actual_cost_usd"] is not None:
            actual = _actual_cost(record["actual_cost_usd"], f"cost_ledger[{index}].actual_cost_usd")
            has_actual_cost = True
        if actual is not None and evidence not in {"provider_invoice", "provider_report", "cloud_invoice"}:
            raise ScorecardError(f"cost_ledger[{index}] needs actual cost evidence")
        if actual is not None:
            total_actual += Decimal(actual)
        normalized_costs.append({
            "window_start_utc": start.isoformat(),
            "window_end_utc": end.isoformat(),
            "provider_attempts": attempts,
            "pilot_cap": cap,
            "llm_mode": mode,
            "actual_cost_usd": actual,
            "evidence_kind": evidence,
        })

    normalized_checkpoints: list[dict[str, Any]] = []
    seen_days: set[int] = set()
    for index, checkpoint in enumerate(checkpoints):
        if not isinstance(checkpoint, dict) or set(checkpoint) - CHECKPOINT_FIELDS:
            raise ScorecardError(f"checkpoints[{index}] has an invalid schema")
        day = checkpoint.get("day")
        if type(day) is not int or day not in {5, 6, 7} or day in seen_days:
            raise ScorecardError("checkpoints must contain at most one record for each day 5, 6, and 7")
        reviewed = _date_value(checkpoint.get("reviewed_utc"), f"checkpoints[{index}].reviewed_utc")
        if reviewed > review_day:
            raise ScorecardError(f"checkpoints[{index}].reviewed_utc is after review_date_utc")
        status = checkpoint.get("status")
        if status not in CHECKPOINT_STATUSES:
            raise ScorecardError(f"checkpoints[{index}].status is invalid")
        seen_days.add(day)
        normalized_checkpoints.append({"day": day, "reviewed_utc": reviewed.isoformat(), "status": status})

    for row in rows:
        if not row["consent"] and any(row[field] for field in ("search_submitted", "suitable_provider_open")):
            raise ScorecardError(f"{row['row_id']} records activity without pilot consent")
        if row["suitable_provider_open"] and not row["search_submitted"]:
            raise ScorecardError(f"{row['row_id']} records a provider open without a search")
        first_search_raw = row["first_search_date_utc"]
        first_search = date.fromisoformat(first_search_raw) if first_search_raw else None
        return_offset = row["later_day_return_days_after_first_search"]
        invite = date.fromisoformat(row["invite_sent_utc"])
        if row["search_submitted"] and (first_search is None or first_search < invite or first_search > review_day):
            raise ScorecardError(f"{row['row_id']} needs a first search date on/after invite and no later than review_date_utc")
        if not row["search_submitted"] and (first_search is not None or return_offset is not None):
            raise ScorecardError(f"{row['row_id']} has search evidence without a submitted search")
        if return_offset is not None and (type(return_offset) is not int or not 1 <= return_offset <= 30):
            raise ScorecardError(f"{row['row_id']} later-day return must be 1-30 days after first search")
        if return_offset is not None and (first_search is None or first_search + timedelta(days=return_offset) > review_day):
            raise ScorecardError(f"{row['row_id']} later-day return is after review_date_utc")
        if return_offset is not None and not row["consent"]:
            raise ScorecardError(f"{row['row_id']} records a return without pilot consent")
    real = [row for row in rows if row["consent"] and row["search_submitted"]]
    suitable = [row for row in real if row["suitable_provider_open"]]
    returns = [row for row in real if row["later_day_return_days_after_first_search"] is not None]
    return {
        "schema": "pilot-scorecard-v1",
        "review_date_utc": review_day.isoformat(),
        "counts": {
            "invited": len(rows),
            "real_submissions": len(real),
            "suitable_provider_opens": len(suitable),
            "later_day_returns_within_30_days": len(returns),
        },
        "costs": {
            "provider_attempts": sum(item["provider_attempts"] for item in normalized_costs),
            "actual_cost_usd": f"{total_actual:.2f}" if has_actual_cost else None,
            "records": normalized_costs,
        },
        "checkpoints": sorted(normalized_checkpoints, key=lambda item: item["day"]),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        payload = json.loads(args.input.read_text(encoding="utf-8"))
        result = validate_payload(payload)
    except (OSError, json.JSONDecodeError, ScorecardError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
