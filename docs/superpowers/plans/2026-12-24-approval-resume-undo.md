# Approval, resume and undo for issue_refund — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans. Steps use `- [ ]`.

**Goal:** A person can approve, reject or edit a held refund; approval executes it exactly once
with the same idempotency key after a fresh dry run and re-score; an executed refund can be undone;
the customer reply after an action comes from a fixed template.

**Architecture:** The admin API (backend) records the decision in `approvals` and moves the action
to `approved`/`rejected` under a row lock. Every money write stays in the MCP server's restricted
writer role: two new write tools, `execute_approved_refund` and `undo_refund`, do the re-check,
re-score (`app.safety.risk.assess`, server-side, from DB facts) and payment change. "Resume" means
executing the stored action, not a LangGraph checkpoint resume: the run already ended at
`awaiting_approval` and there is no checkpointer.

**Tech Stack:** FastAPI, SQLAlchemy 2.0 async, Alembic, MCP Python SDK, pytest (anyio).

**Spec:** the task message (Week 3 step 4) + docs/PLAN.md "Agent architecture".

## Global Constraints

- `ADMIN_API_TOKEN`: min 32 chars, `hmac.compare_digest` on bytes of `b"Bearer " + token`, one
  identical 401 for every failure, never logged; the API refuses to start without it.
- Re-score > 70 (`BLOCK_ABOVE`) never executes. A `blocked` action can never be approved.
- Same idempotency key for the approved execution; approval twice / concurrently → one refund.
- Money in integer paise. No LLM in the reply after an action.

## Approved changes (these override the tasks below where they differ)

1. Lock order everywhere: customer (advisory), action row, payment row. Automatic execution
   (committed in 25a65ff as action, customer, payment) is reordered first, in its own commit.
2. Approved refunds are re-scored under the lock with the current refund count. A higher count
   alone does not refuse; only a score above 70 does. Automatic execution still refuses.
3. `execute_approved_refund(idempotency_key)` takes nothing else: customer, amount and decision
   come from the `actions` and `approvals` rows. `undo_refund(idempotency_key, requested_by)`.
4. An edited amount must be lower than the proposed amount (API 422; the MCP tool checks again).
5. Both tools are in `WRITE_TOOLS`, so the LLM is refused.
6. Race tests: approve + reject, automatic + approved for one customer.
7. Small local commits, then /security-review. No push. `reviewer` is documented as unverified.

Also: grants on `customers` and `approvals` are per column (no name or email); decisions are
refused (409) until the agent run is saved; undo replaces the saved "refunded" reply; the admin
check runs before the body is parsed, so bad JSON without a token is still a 401.

## Review Focus

1. Approve while the API crashed between "decision stored" and "MCP execute" → a repeat approve
   with the same decision resumes and executes once (test: approve, fake MCP down, approve again).
2. Edited amount above the payment's refundable amount → 409, nothing refunded, action `failed`.
3. Customer got another refund between scoring and approval → re-score uses the current count
   (may block).
4. Undo after a later partial refund on the same payment → refused, payment untouched.
5. Approve an action that belongs to a tool other than issue_refund, or a non-pending one → 409.

---

### Task 1: Admin token + migration 0006

**Files:** Create `backend/app/core/admin_auth.py`, `backend/alembic/versions/0006_approval_grants.py`;
modify `backend/app/core/config.py`, `backend/app/main.py`, `.env.example`, `docker-compose.yml`;
tests `backend/tests/api/test_admin_auth.py`, `backend/tests/test_migrations.py`.

- Settings: `admin_api_token: SecretStr | None = None`.
- `require_admin_token(settings) -> str` (raises `AdminAuthConfigError` if missing/<32), called in
  `lifespan` so startup fails. `require_admin` FastAPI dependency: exactly one Authorization header,
  constant-time compare on bytes, else `HTTPException(401, "Unauthorized", {"WWW-Authenticate": "Bearer"})`.
- 0006: `GRANT SELECT ON customers, approvals TO tp_mcp_writer` (re-score needs plan + LTV;
  execution reads the approved amount). Downgrade revokes. Nothing else: payments refund columns
  and actions INSERT/UPDATE are already granted.
- Tests: no header / wrong token / `Basic` / two headers / non-ASCII → identical 401 body+headers;
  short or missing token → startup error; migration up/down round-trip.

### Task 2: `execute_approved_refund` MCP tool (TDD in `mcp_server/tests/test_approvals.py`)

**Files:** modify `mcp_server/ticketpilot_mcp/actions.py`, `server.py`.

`execute_approved_refund(session, params: ExecuteApprovedInput(customer_id, idempotency_key), *, now) -> RefundResultOut`
1. Lock action row. `executed` → replay. Must be `tool == issue_refund`, `status == approved`,
   `params.customer_id` matches, and have an approval row with decision approved/edited; else ToolError.
2. Effective amount = `approval.edited_params.amount_paise` or `action.params.amount_paise`.
3. Per-customer advisory lock; count recent refunds now; lock payment; `_rule_violation` (hard limits).
4. Re-score with `assess(...)` from current facts. `blocked` → action `blocked`, `ok=False`.
   (Auto cap does not apply: a person approved it.) Store new `risk_score`/`risk_breakdown`.
5. Refund, `undo_payload`, `executed_at`, status `executed` (same code as `_execute`, extracted to
   `_apply_refund(action, payment, amount, now)`). `action.params` stays as proposed; the edited
   amount lives in `approvals.edited_params` and in `undo_payload.amount_paise`.

Tests: approved executes once; 5 concurrent calls (`asyncio.gather`) → one refund, rest replay;
edited amount raising the score above 70 → blocked, payment untouched; edited amount above
refundable → failed; `pending_approval`/`blocked`/`rejected` action → ToolError; other customer → ToolError.

### Task 3: `undo_refund` MCP tool

`undo_refund(session, params: UndoRefundInput(customer_id, action_id), *, now) -> UndoResultOut`
- Lock action; `undone` → replay (`replayed=True`); must be `issue_refund`, `executed`, with `undo_payload`.
- Lock payment; refuse (`ok=False`, `PAYMENT_CHANGED`) unless `refunded_amount_paise ==
  previous + amount` and `refunded_at == executed_at`.
- Restore `refunded_amount_paise`, `refunded_at`, `status` from the payload; action `undone`,
  `undone_at=now`; insert audit row `tool="undo_refund"`, key `undo:{action_id}`, `run_id` of
  the original, `status=executed`, params `{action_id, customer_id}`. One transaction.

Tests: undo restores the exact original values; second undo → replay, payment unchanged; undo after
another refund on the payment → refused; not executed → ToolError; audit row written once.

### Task 4: Admin API `backend/app/api/admin_actions.py` (all routes `Depends(require_admin)`)

- `GET /admin/actions/pending?limit=50` → pending_approval actions joined to `agent_runs` for
  `ticket_id` (one query), with params, dry_run_result, risk_score, risk_breakdown.
- `POST /admin/actions/{id}/approve` body `{reviewer: str(1..200), amount_paise: int|None, note: str|None(≤2000)}`.
  In one tx: lock action; `blocked` → 409; if an approval exists: same decision+amount → resume
  (go to execute), else 409; if `pending_approval` → insert approval (`approved`, or `edited` with
  `edited_params={"amount_paise": n}` when it differs), action → `approved`; commit. Then call MCP
  `execute_approved_refund`. Success → ticket `resolved` + `resolved_at`, template reply saved on
  the run (`graph_state.draft_reply`, outcome `action_executed`) and returned. Failure/blocked →
  ticket `escalated`, 409 with the tool's error. MCP unreachable → 503, decision kept, retry resumes.
- `POST /admin/actions/{id}/reject` body `{reviewer, note}`: lock; must be `pending_approval`;
  approval `rejected`; action `rejected`; ticket `escalated`. No MCP call.
- `POST /admin/actions/{id}/undo` body `{reviewer}`: call MCP `undo_refund`; on success ticket → `escalated`
  (a person tells the customer). The tools factory comes from `app.state.agent_runner`.
- Every decision logs one JSON line `{event, action_id, ticket_id, run_id, decision}`; no reviewer
  name, no amounts, no token.

Tests (`mcp_server/tests/test_admin_api.py`: real API + in-process MCP, like `test_risk_flow.py`):
approve executes once; two concurrent approves → one refund; reject executes nothing and escalates;
edited amount re-scored (score + `edited` decision stored); blocked → 409; approve after reject → 409;
undo restores values and second undo changes nothing; no/wrong token → 401 on every route.

### Task 5: Template reply after an action

**Files:** create `backend/app/agents/replies.py`; modify `graph.py` (act node), `runner.py`.
- `refund_reply(amount_paise: int, fully_refunded: bool) -> str` — fixed text, `₹1,234.50` formatting
  with integer math.
- Auto path: after a successful execute the act node ends the run with outcome `action_executed`
  and `draft_reply = refund_reply(...)` from the tool result (no LLM call). Runner maps
  `action_executed` → `TicketStatus.RESOLVED` and sets `resolved_at`.
- Tests: formatting with Indian grouping (`₹0.01`, `₹2,000.00`, `₹1,00,000.00`); graph auto
  refund → template reply, ticket resolved; LLM not called after execute.

Checks per task: targeted pytest, `ruff check . --fix && ruff format .`, `mypy app`. Full suites,
`/code-review`, `/security-review` before the single commit. No evals.
