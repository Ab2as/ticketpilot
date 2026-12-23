"""Write actions in the graph: the LLM proposes, the graph dry-runs and then executes."""

import uuid
from typing import Any

import pytest

from app.agents.graph import AgentResult, TicketContext, run_resolver
from app.agents.mcp_client import ToolResult, ToolUnavailableError
from app.core.config import Settings
from tests.agents.fakes import (
    FakeLLM,
    FakeTools,
    propose_refund_step,
    reply_step,
    tool_step,
    triage_step,
)

CUSTOMER_ID = uuid.UUID("11111111-1111-4111-8111-111111111111")
OTHER_CUSTOMER = "22222222-2222-4222-8222-222222222222"
PAYMENT_ID = "33333333-3333-4333-8333-333333333333"
RUN_ID = uuid.UUID("44444444-4444-4444-8444-444444444444")
CAP = 200_000  # ₹2,000

REPLY = reply_step("We found the duplicate charge and a teammate will review it.")


class RefundTools(FakeTools):
    """issue_refund answers by dry_run flag; "down" makes every issue_refund call fail."""

    def __init__(
        self,
        dry_run: ToolResult | None = None,
        execute: ToolResult | None = None,
        down: bool = False,
    ) -> None:
        super().__init__()
        self._dry = dry_run or ToolResult(ok=True, data={"ok": True, "status": "proposed"})
        self._exec = execute or ToolResult(ok=True, data={"ok": True, "status": "executed"})
        self._down = down

    async def call(self, name: str, args: dict[str, Any]) -> ToolResult:
        if name != "issue_refund":
            return await super().call(name, args)
        self.calls.append((name, dict(args)))
        if self._down:
            raise ToolUnavailableError("connection refused")
        return self._dry if args["dry_run"] else self._exec


def _settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "database_url": "postgresql+asyncpg://unused/unused",
        "agent_max_steps": 4,
        "agent_max_retries": 2,
        "agent_retry_backoff_seconds": 0,
        "mcp_tool_timeout_seconds": 0.05,
        "agent_auto_refund_cap_paise": CAP,
    }
    return Settings(**(base | overrides))


async def _run(llm: FakeLLM, tools: FakeTools) -> AgentResult:
    ticket = TicketContext(
        ticket_id=uuid.uuid4(), customer_id=CUSTOMER_ID, subject="Charged twice", body="Refund me"
    )
    return await run_resolver(ticket, llm=llm, tools=tools, settings=_settings(), run_id=RUN_ID)


def _refund_calls(tools: FakeTools) -> list[dict[str, Any]]:
    return [args for name, args in tools.calls if name == "issue_refund"]


def _expected_args(dry_run: bool, amount: int = 500, index: int = 0) -> dict[str, Any]:
    return {
        "customer_id": str(CUSTOMER_ID),
        "run_id": str(RUN_ID),
        "idempotency_key": f"{RUN_ID}:{index}",
        "payment_id": PAYMENT_ID,
        "amount_paise": amount,
        "reason": "Duplicate charge",
        "dry_run": dry_run,
    }


async def test_llm_calling_write_tool_directly_is_refused() -> None:
    llm = FakeLLM(
        [
            triage_step(),
            tool_step("issue_refund", payment_id=PAYMENT_ID, amount_paise=500, reason="x"),
            REPLY,
        ]
    )
    tools = RefundTools()

    result = await _run(llm, tools)

    assert _refund_calls(tools) == []
    rejected = [s for s in result.steps if s["type"] == "tool_rejected"]
    assert rejected and rejected[0]["tool"] == "issue_refund"
    assert "propose" in rejected[0]["error"]
    assert result.outcome == "replied"


async def test_proposal_is_dry_run_then_executed_with_graph_built_key() -> None:
    llm = FakeLLM([triage_step(), propose_refund_step(PAYMENT_ID, 500), REPLY])
    tools = RefundTools()

    result = await _run(llm, tools)

    assert _refund_calls(tools) == [_expected_args(dry_run=True), _expected_args(dry_run=False)]
    types = [s["type"] for s in result.steps]
    assert types.index("action_dry_run") < types.index("action_executed")
    assert result.outcome == "replied"


async def test_execution_result_reaches_the_llm() -> None:
    llm = FakeLLM([triage_step(), propose_refund_step(PAYMENT_ID, 500), REPLY])

    await _run(llm, RefundTools())

    last_prompt = llm.calls[-1][-1].content
    assert "issue_refund" in last_prompt and "executed" in last_prompt


@pytest.mark.parametrize(
    "extra",
    [
        {"customer_id": OTHER_CUSTOMER},
        {"idempotency_key": "attacker-key"},
        {"dry_run": False},
        {"run_id": str(uuid.uuid4())},
    ],
)
async def test_proposal_cannot_set_graph_owned_fields(extra: dict[str, Any]) -> None:
    llm = FakeLLM([triage_step(), propose_refund_step(PAYMENT_ID, 500, **extra), REPLY])
    tools = RefundTools()

    result = await _run(llm, tools)

    assert _refund_calls(tools) == []
    assert "invalid_output" in [s["type"] for s in result.steps]


@pytest.mark.parametrize("amount", [0, -100])
async def test_proposal_amount_must_be_positive(amount: int) -> None:
    llm = FakeLLM([triage_step(), propose_refund_step(PAYMENT_ID, amount), REPLY])
    tools = RefundTools()

    await _run(llm, tools)

    assert _refund_calls(tools) == []


async def test_proposal_for_another_tool_is_rejected() -> None:
    bad = propose_refund_step(PAYMENT_ID, 500).replace('"issue_refund"', '"change_plan"')
    llm = FakeLLM([triage_step(), bad, REPLY])
    tools = RefundTools()

    await _run(llm, tools)

    assert _refund_calls(tools) == []


@pytest.mark.parametrize(
    "dry_run",
    [
        ToolResult(ok=True, data={"ok": False, "error": "amount exceeds refundable amount"}),
        ToolResult(ok=False, error="this idempotency key was already used"),
    ],
)
async def test_failed_dry_run_is_not_executed(dry_run: ToolResult) -> None:
    llm = FakeLLM([triage_step(), propose_refund_step(PAYMENT_ID, 500), REPLY])
    tools = RefundTools(dry_run=dry_run)

    result = await _run(llm, tools)

    assert _refund_calls(tools) == [_expected_args(dry_run=True)]
    assert "action_executed" not in [s["type"] for s in result.steps]
    assert result.outcome == "replied"


async def test_second_proposal_in_one_run_goes_to_human() -> None:
    llm = FakeLLM(
        [triage_step(), propose_refund_step(PAYMENT_ID, 500), propose_refund_step(PAYMENT_ID, 300)]
    )
    tools = RefundTools()

    result = await _run(llm, tools)

    assert len(_refund_calls(tools)) == 2  # dry run + execute of the first proposal only
    assert result.outcome == "needs_human"
    assert result.reason == "action_limit"


async def test_refund_above_auto_cap_goes_to_human_without_calling_the_tool() -> None:
    llm = FakeLLM([triage_step(), propose_refund_step(PAYMENT_ID, CAP + 1)])
    tools = RefundTools()

    result = await _run(llm, tools)

    assert _refund_calls(tools) == []
    assert result.outcome == "needs_human"
    assert result.reason == "above_auto_refund_cap"


async def test_refund_exactly_at_auto_cap_runs() -> None:
    llm = FakeLLM([triage_step(), propose_refund_step(PAYMENT_ID, CAP), REPLY])
    tools = RefundTools()

    await _run(llm, tools)

    assert [a["dry_run"] for a in _refund_calls(tools)] == [True, False]


async def test_write_tool_down_retries_with_same_key_then_goes_to_human() -> None:
    llm = FakeLLM([triage_step(), propose_refund_step(PAYMENT_ID, 500)])
    tools = RefundTools(down=True)

    result = await _run(llm, tools)

    calls = _refund_calls(tools)
    assert len(calls) == 3  # 1 try + agent_max_retries
    assert all(c == _expected_args(dry_run=True) for c in calls)
    assert result.outcome == "needs_human"
    assert result.reason == "tool_unavailable"


async def test_execute_failure_after_dry_run_goes_to_human() -> None:
    llm = FakeLLM([triage_step(), propose_refund_step(PAYMENT_ID, 500), REPLY])
    tools = RefundTools(execute=ToolResult(ok=True, data={"ok": False, "error": "changed"}))

    result = await _run(llm, tools)

    assert [a["dry_run"] for a in _refund_calls(tools)] == [True, False]
    assert result.outcome == "needs_human"
    assert result.reason == "action_failed"
