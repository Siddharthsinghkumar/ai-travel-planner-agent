# Offline pilot scorecard

`scripts/pilot_scorecard.py` turns a restricted owner-maintained JSON record
into denominator-aware counts. It does not read application analytics, contact
travellers, call providers, estimate spend, or claim revenue. The existing
daily analytics table is aggregate-only, so it cannot establish unique
anonymous denominators or whether a provider open was suitable.

## Input schema

```json
{
  "review_date_utc": "YYYY-MM-DD",
  "cohort": [
    {
      "row_id": "C-01",
      "invite_sent_utc": "YYYY-MM-DD",
      "consent": true,
      "search_submitted": true,
      "first_search_date_utc": "YYYY-MM-DD",
      "suitable_provider_open": false,
      "later_day_return_days_after_first_search": null
    }
  ],
  "cost_ledger": [
    {
      "window_start_utc": "YYYY-MM-DD",
      "window_end_utc": "YYYY-MM-DD",
      "provider_attempts": 0,
      "pilot_cap": 10,
      "llm_mode": "local|cloud|unknown",
      "actual_cost_usd": null,
      "evidence_kind": "none|provider_report|provider_invoice|cloud_invoice"
    }
  ],
  "checkpoints": [
    {"day": 5, "reviewed_utc": "YYYY-MM-DD", "status": "review"},
    {"day": 6, "reviewed_utc": "YYYY-MM-DD", "status": "hold"},
    {"day": 7, "reviewed_utc": "YYYY-MM-DD", "status": "widen"}
  ]
}
```

Rows are anonymous and locally generated. A submitted row must include
`first_search_date_utc` on or after its invite and no later than the review date.
`later_day_return_days_after_first_search` must be an integer from 1 through 30;
the implied return date must also be no later than the review date. This stores
no return date and prevents a same-day re-search or future return from being
counted. The 30-day window starts at the participant’s first recorded search,
not at invite delivery. Use `null` when there is no manually confirmed return.
Do not add names, emails, phone
numbers, queries, itineraries, URLs, tokens, booking IDs, or free-text notes.
Booleans must be manually reviewed evidence; missing/unknown evidence is not a
`true` value. Duplicate row IDs, invalid/future dates, duplicate checkpoints,
over-cap attempts, simulated/estimated costs, revenue fields, and unsupported
fields are rejected. An actual non-zero cost requires an invoice or provider
report evidence label; the tool never calculates revenue or cost per user.

Run offline:

```bash
venv/bin/python scripts/pilot_scorecard.py --input pilot-scorecard.json --output pilot-scorecard-result.json
```

The output reports `invited`, `real_submissions`, `suitable_provider_opens`,
and `later_day_returns_within_30_days`, plus provider-attempt totals, actual
cost records, and day 5/6/7 checkpoint records. Missing actual-cost evidence
is reported as `null`, never as a zero-cost claim. These are operational
observations, not success, retention, financial, or legal claims.

## Retention/deletion note

The transparency operations document intentionally does not promise a server
retention period. Current code has bounded in-memory session TTL cleanup and
operator-managed database/backup retention, but no general participant-row
deletion workflow. Review and remove this scorecard and manual ledger after the
30-day follow-up through the owner’s approved process; record only an erasure
request ID/status in any cohort ledger. Existing database rows and backups are
not purged or altered by this tool.
