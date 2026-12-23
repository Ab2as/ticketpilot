# Risk scoring and routing – Plan (Week 3 step 3)

**Goal:** Every proposed action gets a deterministic risk score (0–100) with a breakdown,
stored on its `actions` row, and is routed: auto (< 30), approval (30–70), blocked (> 70).
The ₹2,000 cap stays a hard limit. No approval API or undo yet.

## Inputs and where they come from

| Factor | Source (never the LLM) |
| --- | --- |
| action type | the validated proposal (`issue_refund`) |
| amount | the proposal, already accepted by the dry run |
| refunds_last_30_days, plan, lifetime value | `get_customer`, called by the graph itself with the ticket's customer_id after the dry run |
| payment already partly refunded | new `previously_refunded_paise` field in the dry-run result (same transaction that checked the rules) |

Not inputs: triage category, the LLM's thought/confidence, anything from earlier LLM-driven
tool results. `RiskInput` simply has no field for them.

## Clock for the 30-day window

The window uses the **MCP server's clock** (`ticketpilot_mcp.clock.now`): the real UTC time,
or `REFERENCE_NOW` when set in local/test/demo (refused in prod). Reasons:
- `refunds_last_30_days` is already computed there, in SQL, by `get_customer`; the backend
  just reads the number. One place decides "now", so the agent's view and the score agree.
- Config says `REFERENCE_NOW` is read only by `clock.now()`; the backend must not read it.
- The seed data is fixed around 2026-12-01, so in the demo the pinned clock keeps demo5 at
  5 recent refunds; in prod it is the real clock.

## Weights (`backend/app/safety/risk_config.py`, one place)

| Factor | Points |
| --- | --- |
| action `issue_refund` | 10 |
| amount ≤ ₹1,000 / ≤ ₹2,000 / ≤ ₹10,000 / ≤ ₹1,00,000 / more | 0 / 5 / 15 / 25 / 35 |
| refunds in last 30 days | 10 each, max 50 |
| plan free / basic / pro | 10 / 5 / 0 |
| amount > lifetime value | 15 |
| payment already partly refunded | 15 |

Score = sum, clamped to 0–100. Thresholds `AUTO_BELOW = 30`, `BLOCK_ABOVE = 70` live there too.
The ₹2,000 cap stays in Settings (`AGENT_AUTO_REFUND_CAP_PAISE`).

Demo check: demo1 ₹1,799 → 10+5+0+5+0 = **20, auto**. demo5 profile with a new ₹1,000
refund → 10+0+50+5+15 = **80, blocked**. demo8 ₹3,69,998 → 10+35+0+0+0 = **45, approval**
(and over the cap anyway). Note: in the live seed all of demo5's payments are fully refunded,
so a real demo5 run is stopped by the dry run before scoring; the table test uses demo5's
profile with a hypothetical new payment.

## Routing

`route(score, amount, cap)`: score > 70 → **blocked**; score ≥ 30 or amount > cap →
**approval**; else **auto**. So over the cap is at least approval and never auto.
**Behaviour change:** today over-cap refunds go straight to a human without a dry run. Now
they are dry-run, scored and saved as `pending_approval`, so the approval step has a row to act on.

## Changes

1. **`backend/app/safety/risk.py`** (pure): `RiskInput`, `RiskFactor {factor, points, detail}`,
   `RiskAssessment {score, factors, route, route_reasons}`, `score_action(RiskInput)`,
   `route_action(score, amount_paise, cap_paise)`.
2. **Migration 0005**: `actions.risk_breakdown` JSONB (nullable) and new status `blocked`
   (check constraint updated). Reversible.
3. **MCP `actions.py`**:
   - dry-run result gains `previously_refunded_paise`.
   - new graph-only write tool `record_risk(customer_id, run_id, idempotency_key, risk_score,
     risk_breakdown, route)`: only on a `proposed` row of the same run and customer; sets
     score and breakdown, and status to `pending_approval` / `blocked` (auto stays `proposed`).
   - execute now also refuses unless the row was scored with route `auto` and score < 30
     (second line of defence: a graph bug cannot execute an unscored or held action).
4. **Graph `act` node**: action limit → dry run → (rules fail: back to LLM, as now) →
   `get_customer` → score → `record_risk` → auto: execute; approval: end with outcome
   `awaiting_approval`; blocked: needs_human `risk_blocked`. Records a `risk_scored` step with
   the breakdown. Tool failures → needs_human, as now. `record_risk` added to `WRITE_TOOLS`.
5. **Runner**: outcome `awaiting_approval` → ticket `awaiting_approval`; the draft reply is
   the holding reply. (Resuming after approval comes with the approval API: the action row
   holds everything needed to execute by key.)

## Tests first

- `tests/safety/test_risk.py`: demo table (inputs from the seed dataset), breakdown points
  sum to the score, boundaries 29/30/70/71, cap (= cap auto, cap+1 approval, cap+1 with 71
  blocked), clamp at 100, partly-refunded adds 15.
- graph: changing the triage category gives the same score and `record_risk` args; an LLM
  thought claiming high confidence changes nothing; approval → no execute call and outcome
  `awaiting_approval`; blocked → no execute, needs_human; auto → execute after `record_risk`;
  over-cap → approval; `get_customer` down → needs_human; LLM calling `record_risk` refused.
- MCP: `record_risk` stores score/breakdown/status; refuses non-proposed rows and other runs;
  execute refused when unscored, pending_approval or blocked; dry run reports
  `previously_refunded_paise`.
- API: a ticket that routes to approval ends `awaiting_approval` with a `pending_approval`
  row holding the score and breakdown. Migration 0005 up/down.

Checks: targeted tests, ruff, mypy, full suites before commit. No evals.
