#!/usr/bin/env python3
"""Reconcile outbound SerpAPI attempt metrics with a provider usage report.

The report is a JSON object with `period` and `search_endpoint_calls` (or
`billed_searches`). The metrics snapshot is Prometheus text. The sum of the
flight-search, booking-options and health-probe attempt samples must equal the
provider's `/search` endpoint call count for the same period. `/account.json`
quota probes are excluded.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path

from prometheus_client.parser import text_string_to_metric_families

ATTEMPT_SAMPLES = {
    "airline_attempts_per_request_sum",
    "booking_options_outbound_attempts_total",
    "airline_health_outbound_attempts_total",
}


def metric_snapshot(metrics_text: str) -> dict[str, int]:
    values: dict[str, int] = {}
    for family in text_string_to_metric_families(metrics_text):
        for sample in family.samples:
            if sample.name in ATTEMPT_SAMPLES:
                value = float(sample.value)
                if not math.isfinite(value) or value < 0 or not value.is_integer():
                    raise ValueError(f"invalid non-integer or negative metric {sample.name}={sample.value}")
                values[sample.name] = int(value)
    missing = ATTEMPT_SAMPLES - values.keys()
    if missing:
        raise ValueError(f"missing required metric series: {sorted(missing)}")
    return values


def metric_attempts(metrics_text: str) -> int:
    return sum(metric_snapshot(metrics_text).values())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", required=True)
    parser.add_argument("--metrics-start", required=True)
    parser.add_argument("--metrics-end", required=True)
    args = parser.parse_args()

    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    billed = report.get("search_endpoint_calls", report.get("billed_searches"))
    if billed is None:
        print("ERROR: report must include search_endpoint_calls or billed_searches", file=sys.stderr)
        return 2

    window_start = report.get("window_start")
    window_end = report.get("window_end")
    try:
        start_dt = datetime.fromisoformat(str(window_start).replace("Z", "+00:00"))
        end_dt = datetime.fromisoformat(str(window_end).replace("Z", "+00:00"))
    except ValueError:
        print("ERROR: report window timestamps must be ISO-8601", file=sys.stderr)
        return 2
    if not window_start or not window_end or start_dt.tzinfo is None or end_dt.tzinfo is None or start_dt >= end_dt:
        print("ERROR: report must include ordered window_start and window_end", file=sys.stderr)
        return 2
    if args.metrics_start == args.metrics_end:
        print("ERROR: paired metric snapshots must be distinct", file=sys.stderr)
        return 2
    try:
        start_values = metric_snapshot(Path(args.metrics_start).read_text(encoding="utf-8"))
        end_values = metric_snapshot(Path(args.metrics_end).read_text(encoding="utf-8"))
        billed_int = int(billed)
    except (OSError, ValueError, TypeError):
        print("ERROR: invalid metric snapshot or provider count", file=sys.stderr)
        return 2
    decreases = {name: (start_values[name], end_values[name]) for name in ATTEMPT_SAMPLES if end_values[name] < start_values[name]}
    if decreases:
        print(f"ERROR: metric counter reset detected: {decreases}", file=sys.stderr)
        return 2
    if not isinstance(billed, (int, float)) or not math.isfinite(float(billed)) or billed_int != billed or billed_int < 0:
        print("ERROR: provider count must be a non-negative integer", file=sys.stderr)
        return 2
    attempts = sum(end_values[name] - start_values[name] for name in ATTEMPT_SAMPLES)
    delta = attempts - billed_int
    print(
        f"period={report.get('period', 'unknown')} window={window_start}/{window_end} "
        f"metric_attempts={attempts} "
        f"provider_search_endpoint_calls={int(billed)} "
        f"delta={delta}"
    )
    return 0 if delta == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
