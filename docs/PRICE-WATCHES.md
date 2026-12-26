# Durable price watches

Price watches are an explicit, owner-scoped opt-in created by
`POST /booking/track-price`. The selected flight must be persisted as a local
hold with a three-letter route, `YYYY-MM-DD` travel date, positive `price_inr`,
and `INR` currency. Watches expire within `PRICE_WATCH_MAX_DAYS` (30 days by
default) and can be stopped at any time.

## API contract

- `GET /price-tracking/watches` lists the authenticated owner's active watches.
  Add `?include_stopped=true` for history.
- `POST /price-tracking/refresh?watch_id=<id>` performs a bounded manual
  refresh. By default only the successful-search cache is read. A cold cache
  is reported as `cache_miss` and does not trigger a provider request. An
  operator may explicitly set `PRICE_WATCH_PROVIDER_POLLING_ENABLED=true` to
  allow a bounded canonical flight search for cold watches; the response then
  reports `provider_polling: true` and `provider_attempted`.
- `POST /price-tracking/watches/{watch_id}/stop` stops an owner-owned watch.
- `GET /price-tracking/alerts` returns durable, in-app `PriceDropAlert` rows;
  `POST /price-tracking/alerts/{alert_id}/ack` acknowledges one.

The background tracker runs the same bounded refresh after restart (still
cache-only unless the explicit opt-in is enabled). A lease
on each watch prevents concurrent workers from checking the same row, and
failed checks use bounded exponential backoff. No external scheduler is
required: an operator may call the refresh endpoint after a sleeping instance
resumes, or invoke the existing runtime loop in a worker process.

Cold-cache provider polling is opt-in only. It reuses the canonical flight
search, which enforces per-principal and pilot-wide allowances on every
outbound attempt/retry, and only accepts the saved flight's booking token or
flight number/airline identity. A cheaper different flight is never treated as
the watched fare. Polls are bounded by the existing provider retry/rate limits
and `PRICE_WATCH_PROVIDER_TIMEOUT_SECONDS` (20 seconds by default).
