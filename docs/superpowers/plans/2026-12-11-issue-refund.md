# issue_refund (dry run, idempotency, audit log) – Plan

**Goal:** The resolver can propose a refund; the graph dry-runs it, then executes it through an
`issue_refund` MCP write tool that is idempotent and writes an audit row. No risk scoring,
approval or undo yet.

**Spec:** user request (Week 3 step 2) + docs/PLAN.md "Agent architecture".

## Findings that shape the design

1. `actions.run_id` is an FK to `agent_runs`, but the runner only inserts `agent_runs` at the
   end of a run. An action written mid-run would fail the FK. → the runner inserts the
   `agent_runs` row at run start and updates it in `_save`.
2. `actions.risk_score` is `NOT NULL`. Writing `0` would read as "scored low risk". → migration
   makes it nullable (`NULL` = not scored yet).
3. The MCP server's only DB access is one engine with `default_transaction_read_only=on` and the
   app's owner login.

## Database access (proposal)

New Alembic migration `0004` creates two NOLOGIN group roles and grants (reversible downgrade
drops them):

| Role | Grants |
| --- | --- |
| `tp_mcp_reader` | `SELECT` on the tables the read tools use. Nothing else. |
| `tp_mcp_writer` | `SELECT` on `orders`, `payments`, `actions`; `UPDATE (refunded_amount_paise, refunded_at, status)` on `payments`; `INSERT, UPDATE` on `actions`. No access to customers, tickets, kb, etc. |

- Read engine: unchanged (`default_transaction_read_only=on`) **plus** `role=tp_mcp_reader`
  in `server_settings`, so it gets stronger, not weaker.
- Write engine: new `create_write_engine()` in `db.py`, `role=tp_mcp_writer`, same statement
  timeout. It is passed **only** into the write module; read tools never see it.
- No new secrets: the existing login assumes the role at connect time. Limitation: this guards
  against tool bugs (a role-level SQL error), not a stolen login. Stronger follow-up for AWS:
  two LOGIN roles with their own passwords (`MCP_READ_DATABASE_URL`, `MCP_WRITE_DATABASE_URL`).

## Tool contract (all logic in `mcp_server/ticketpilot_mcp/actions.py`)

`issue_refund(customer_id, run_id, idempotency_key, payment_id, amount_paise, reason, dry_run)`
→ `RefundResultOut {ok, status, action_id, payment_id, amount_paise, refundable_before_paise,
refundable_after_paise, error}`. Pydantic: `amount_paise > 0`, `reason` 1–500 chars,
`idempotency_key` ≤ 128 chars.

One `actions` row per key; its status moves `proposed` → `executed` (or `failed`):

- **dry_run=true:** row with key exists → return stored result, write nothing. Else validate
  (below) and insert row: `status=proposed` (valid) or `failed` (invalid), `dry_run_result`
  set, `executed_at` NULL. Payments untouched. Unique-key race → return the existing row.
- **dry_run=false:** `SELECT … FOR UPDATE` the row by key.
  - none → error "dry run required"; `executed` → return stored result (no second refund);
    `failed` → error; params differ from the dry run's → error "key reused with different params".
  - `proposed` → lock payment `FOR UPDATE`, **re-validate**, update
    `refunded_amount_paise`, `refunded_at`, `status` (`partially_refunded`/`refunded`), set row
    `executed`, `executed_at`, `undo_payload = {payment_id, amount_paise,
    previous_refunded_amount_paise, previous_refunded_at, previous_status}`. One transaction.
- **Validation:** payment joined to `orders.customer_id = customer_id` (another customer's
  payment gets the same "not found" as a missing one); payment status `succeeded` or
  `partially_refunded`; already `refunded`/remaining 0 → "already fully refunded";
  `amount_paise > amount_paise - refunded_amount_paise` → "exceeds refundable amount".
- Registered in `server.py` with `destructive_hint=True, idempotent_hint=True`; logged by
  `_logged` like the others (no args/amounts in logs).

## Graph changes (`backend/app/agents/`)

- `AgentDecision.action` gains `"propose"` with `proposal: RefundProposal`
  (`action: Literal["issue_refund"]`, `payment_id: UUID`, `amount_paise: int > 0`,
  `reason: str`; `extra="forbid"`, so `customer_id`, `idempotency_key`, `dry_run` from the LLM
  are rejected).
- `tools.py`: `WRITE_TOOLS = {"issue_refund", …}`; `build_tool_args` rejects them with
  "write tools cannot be called; propose the action instead". `READ_TOOLS` unchanged.
- New node `act`: builds args from `ticket.customer_id`, `run_id`, key `f"{run_id}:{index}"`
  (index = actions taken this run), calls `dry_run=true`; only on `ok` calls `dry_run=false`
  with the same key. Timeouts + retries with backoff (safe: same key). Unavailable → needs_human.
  Result goes back to the agent as a tool result to draft the reply.
- Cap: 1 action per run in code; a second proposal → needs_human.
- `run_resolver(..., run_id)`; runner passes its `run_id` and inserts the `agent_runs` row first.
- Resolver prompt: document the `propose` answer format.

## Tests first

`mcp_server/tests/test_refunds.py` (own writable seeded DB, module scope, so read tests'
shared DB stays untouched):
- dry run changes no payment data and writes a `proposed` row with `executed_at` NULL
- same key executed twice → refunded once, second call returns the stored result
- two concurrent executes with the same key → refunded once
- over-refund rejected (full and after a partial refund); fully refunded payment rejected
- another customer's payment rejected, same error as a missing one
- `amount_paise <= 0` rejected by schema
- execute without dry run rejected; same key with different params rejected
- payment changed between dry run and execute → re-validation rejects
- undo_payload holds the previous values; payment status updated
- writer role cannot update `customers`; reader role cannot write anything

`backend/tests/agents/test_graph_actions.py` (fake LLM + fake ToolClient):
- LLM answering `{"action":"tool","tool":"issue_refund",…}` is refused; client never sees a write call
- proposal → dry run then execute, key `f"{run_id}:0"`, customer_id from the ticket
- proposal containing `customer_id` / `idempotency_key` / `dry_run` rejected
- failed dry run → no execute call
- second proposal in one run → needs_human
- write tool unavailable → retries with the same key, then needs_human

Runner test: `agent_runs` row exists before any action is written.

## Checks

Targeted pytest, then ruff + mypy; full suites before commit. No evals (prompt changes, so
evals are owed later).

## Open questions

1. **Reply check:** `claims_action` rejects any reply saying an action happened. Keep it
   unchanged for this step (reply describes findings only), or allow action claims only when
   this run executed an action? I recommend keeping it unchanged until the approval step.
2. **₹2,000 auto-cap:** PLAN.md lists it as a hard limit. Without approval yet, every refund
   that passes the dry run executes. Add the cap now in the `act` node (above it →
   needs_human)? I recommend yes.
