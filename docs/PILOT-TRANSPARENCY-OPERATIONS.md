# L’ÉVASION pilot transparency and feedback playbook

Status: ready for owner review; no invitations or provider calls are authorized by this document.

This is a free learning pilot. It has no payment flow, ticket sale, account,
passenger-ID collection, or booking guarantee. A search may make a real provider
request and the planner may use local or cloud LLM infrastructure, depending on
the configured pilot. The UI discloses this before a traveler uses it.

When `PILOT_RELEASE_GATE=1`, new raw `session_history` writes are skipped, but
the in-memory session, existing records, application/provider/LLM logs, backups,
and booking-handoff data are not automatically erased. Use the owner-approved
scorecard and erasure process below; do not infer deletion from the browser UI.

## Owner gate before inviting anyone

The operator records the reviewed release, invite count, provider allowance,
support owner, and deletion route. Do not guess a retention period: the owner
must confirm what server logs or successful-search records exist after checking
the deployed configuration. Never paste invite tokens, raw itineraries, email
addresses, phone numbers, or payment details into the cohort ledger.

## Invite copy — one discovery traveler

> Hi — I’m reviewing a small, free L’ÉVASION flight-planning pilot for an
> upcoming trip. It can return options and, if available, open an airline or
> OTA page; prices and availability belong to that external site and can
> change. There is no payment or ticket purchase in the pilot. A real provider
> request may be made, and the assistant may run locally or in the cloud.
> Please do not enter passport, passenger ID, contact, payment, or secret
> information. If you try it, tell me privately what was useful, what you
> checked elsewhere, and whether you would return. Reply privately if you have
> a support or erasure request; I will confirm what can be removed.

## Invite copy — five-traveler review group

> We are reviewing five places in a free L’ÉVASION flight-planning pilot. You
> may submit a real trip, but please keep the request to route/date/constraint
> details and omit names, passenger IDs, passport, contact, payment, and secret
> information. The pilot may send a real search to a provider and may use local
> or cloud AI. Any airline/OTA page, fare, availability, baggage rule, or
> purchase decision is controlled by that external site. There is no payment or
> ticket sale here. After trying it, reply privately with: what you tried,
> whether a result was suitable, what you verified elsewhere, whether you
> opened a provider, and whether you would return. Ask privately for support or
> erasure; do not put raw itineraries or invite tokens in the group chat.

## Onboarding and safe feedback text

1. Share the reviewed invite through the owner-approved private channel. The
   traveler enters the token in the search or provider-handoff prompt; it is
   stored in that browser and can be cleared from the transparency panel.
2. Ask the traveler to try one realistic search only after confirming the
   provider allowance and the live-window owner. A suitable provider open is a
   click, not a purchase or a claim that the fare was available.
3. Collect feedback privately using the template below. Keep only a cohort row
   and a short, redacted issue summary. If a traveler asks for erasure, record
   the request ID and status, not the itinerary or contact details.

### Manual cohort ledger (minimal)

| Anonymous row ID | Invite sent (UTC) | Consent to pilot + private feedback? | Search submitted? | Suitable provider open? | Later-day return? | Feedback status | Erasure request ID/status |
|---|---|---|---:|---:|---:|---|---|
| C-01 | YYYY-MM-DD | yes/no | yes/no | yes/no | yes/no | pending/received | none or ER-### / open/closed |

Use a locally generated row ID. Keep the ledger in an owner-controlled file
with restricted permissions; do not add names, email addresses, phone numbers,
queries, itineraries, tokens, or payment information.

### Consent and support status clipboard

Use one row per anonymous ID and only the status values below. `yes` means the
traveler saw the pilot explanation and agreed to try it and provide optional
private feedback; silence is not consent. `support_open` or `erase_open` means
pause widening access for that row until the owner closes it.

| Anonymous row ID | Disclosure seen? | Pilot consent? | Feedback optional acknowledged? | Support status | Erasure status | Owner next action |
|---|---|---|---|---|---|---|
| C-01 | yes/no | yes/no | yes/no | none/open/closed | none/open/closed | review / pause / close |

Never copy the traveler’s reply into this table. Keep only a redacted category
and an owner action.

### Private feedback form

```text
Anonymous row ID:
What did you try (short category only, no route/date)?
Did the result look suitable? yes / no / unsure
Did you verify anything elsewhere? yes / no (one sentence, no URL needed)
Did you open an airline/OTA page? yes / no
Would you return for another search? yes / no / unsure
What was confusing or unsafe?
Support or erasure request? yes / no
```

### Per-participant return tally (no itinerary data)

Count a return only when the same anonymous row is seen on a later UTC calendar
day after its first search, within 30 days of that first search. Do not store
the date, route, query, cookie, or device identifier in this manual sheet;
record only a bounded count and review state. Use the entry rules in
[`docs/PILOT-SCORECARD.md`](PILOT-SCORECARD.md) for the owner record.

| Anonymous row ID | Searches in pilot (0/1/2/3+) | Later-day returns (0/1/2+) | Within 30 days? | Suitable open count (0/1/2+) | Reviewed by/UTC |
|---|---:|---:|---|---:|---|
| C-01 | 0 | 0 | unknown | 0 | — |

The aggregate target is 3 later-day returns among 20 invitees within 30 days of
their first search;
this tally is a learning signal, not a user profile or a claim about retention.

## Retention and deletion process

- At intake, tell the traveler that the browser may retain an invite token until
  cleared and that the current UI may keep a successful search/response visible
  in the open session. **Clear invite** removes the browser token and resets
  provider-link state, but flight results may remain visible; it does not delete
  server, provider, log, backup, or in-memory copies. Do not promise durable-
  history behavior or a server period.
- For an erasure request, assign `ER-###`, acknowledge privately, pause any
  further pilot use if needed, inspect only the configured pilot records/logs,
  remove the minimum matching data that the owner is authorized to remove, and
  record `closed` with the UTC time and a category (for example, `browser`
  or `server-record`). Do not copy the underlying content into the ledger.
- Ask the traveler to use **Clear invite** in the panel and clear site data in
  their own browser if they want to remove the local token. The operator must
  not request or retain the token.
- If retention or deletion capability is uncertain, say so and escalate to the
  pilot owner; never claim deletion completed without evidence.
- Use [`docs/PILOT-SCORECARD.md`](PILOT-SCORECARD.md) and its bounded owner
  record for denominator-aware review; it does not purge records or establish
  deletion evidence.

## Manual cost and provider ledger (no financial claims)

| Window (UTC) | Anonymous cohort ID | Provider attempts (count only) | Pilot cap | LLM mode label (local/cloud/unknown) | Owner note |
|---|---|---:|---:|---|---|
| YYYY-MM-DD..YYYY-MM-DD | C-01..C-05 | 0 | owner-set | unknown | no raw request data |

Record provider counters before and after an owner-authorized live window. Do
not infer cost, revenue, conversion, or savings from a click; invoices and
quotas remain owner/provider evidence outside this template.

## One- and five-traveler review gate

- **One traveler:** owner reviews the copy, checks the release transparency UI
  and clear-invite action, confirms the support route, and records one redacted
  feedback row. This is a discovery check, not launch evidence.
- **Five travelers:** owner reviews five redacted rows, confirms no prohibited
  fields were collected, checks provider-attempt counts against the cap, and
  resolves any support/erasure request before widening access.
- **Target scale decision:** invite up to 20 only after the owner approves the
  five-traveler review. The target signal is 20 invitees, 10 real submissions,
  5 confirmed suitable provider opens, and 3 later-day returns within 30 days of
  the first search.
  These are learning criteria, not success or financial claims.

## 20-person scale review record

| Metric | Target | Observed count | Evidence location (redacted) | Decision/owner |
|---|---:|---:|---|---|
| Invited | 20 |  | cohort ledger | hold / widen / stop |
| Real submissions | 10 |  | aggregate event/count note | hold / widen / stop |
| Suitable provider opens | 5 |  | aggregate handoff note | hold / widen / stop |
| Later-day returns within 30 days of first search | 3 |  | aggregate return note | hold / widen / stop |

Stop and review if a traveler reports sensitive-data exposure, an unexpected
provider request, an unexplained cap breach, a misleading price, or an
unresolved erasure request. Keep the feedback and cost ledgers minimal and
private; they are operational evidence, not a public user list.
