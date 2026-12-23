# Per-customer refund recount at execution + record_risk size limit – Plan

## Shared count (same clock and window as scoring)

`repository.count_recent_refunds(session, customer_id, now) -> int`: payments of the
customer's orders with `refunded_at >= now - 30 days`, **no upper bound**, so a refund
stamped later than a frozen REFERENCE_NOW still counts. `get_customer` uses it for
`refunds_last_30_days`, so scoring and the recount share one definition. The writer role can
already SELECT orders and payments. (Removes the now-resolved TODO there.)

## What the action was scored with

`record_risk` gets a required `refunds_last_30_days` (the count the score used, from the
graph's `get_customer`). It is stored in `risk_breakdown` under the server-set key
`scored_refunds_last_30_days`, next to `route`. No migration.

## Shared recount (`actions.py`, used by execute now and by approval later)

`lock_and_recount_refunds(session, action, customer_id, now) -> str | None`:
1. `SELECT pg_advisory_xact_lock(hashtextextended(:customer_id, 0))`: a transaction lock,
   released only at commit/rollback, so it is held through the refund and its audit row.
   A hash collision only serializes two customers; it never skips the check.
2. Recount with `count_recent_refunds`; if it is higher than the stored scored count →
   return `REFUND_COUNT_CHANGED`, else `None`. A missing stored count also refuses.

`_execute` order: lock action row → `_require_same_action` / status / risk gate → **advisory
lock + recount** → lock payment → rules → refund → commit. On `REFUND_COUNT_CHANGED` the row
becomes `failed` and the result is `ok=False`; the graph already hands over on a failed
execution (`action_failed`). Lock order is always action row → customer → payment.

## record_risk size limit

`risk_breakdown` becomes a typed, `extra="forbid"` model: at most 10 factors
(`factor` ≤ 64 chars, `points` −100..100, `detail` ≤ 200 chars) and at most 5
`route_reasons` (≤ 64 chars each). Anything larger or with unknown keys is a validation error.

## Tests first

MCP `test_refunds.py`:
- same customer, two payments, both scored with count 0; first executes, second refused with
  `REFUND_COUNT_CHANGED`, row `failed`, payment untouched
- **concurrent**: those two executes via `asyncio.gather` → exactly one refund
- **concurrent**, two different customers → both refunded
- a refund stamped after the frozen clock (`refunded_at = ANCHOR + 5 days`, execute with
  `now=ANCHOR`) is counted → refused
- record_risk rejects: 11 factors, a 201-char detail, 6 route reasons, an unknown key,
  missing `refunds_last_30_days`
- `count_recent_refunds` matches `get_customer` (existing get_customer tests stay green)

Graph: `record_risk` args carry `refunds_last_30_days` from `get_customer`.
End-to-end flow test stays green.

Checks: targeted tests, ruff, mypy, full suites. No evals (no prompt or agent behaviour
change beyond the extra field).
