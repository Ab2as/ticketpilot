"""Write actions in the graph: the LLM proposes; the graph dry-runs, scores, routes, executes."""

import uuid
from typing import Any

import pytest

from app.agents.graph import AgentResult, TicketContext, run_resolver
from app.agents.mcp_client import ToolResult
from app.agents.replies import refund_reply
from app.core.config import Settings
from tests.agents.fakes import (
    FakeLLM,
    FakeTools,
    RefundTools,
    customer,
    propose_refund_step,
    reply_step,
    review_step,
    tool_step,
    triage_step,
)

pytestmark = pytest.mark.usefixtures("seen_ids_rule_off")

CUSTOMER_ID = uuid.UUID("11111111-1111-4111-8111-111111111111")
OTHER_CUSTOMER = "22222222-2222-4222-8222-222222222222"
PAYMENT_ID = "33333333-3333-4333-8333-333333333333"
RUN_ID = uuid.UUID("44444444-4444-4444-8444-444444444444")
CAP = 200_000  # ₹2,000

# The ticket asks for a refund, so only replying hands it to a person (test_graph_evidence.py).
REPLY = reply_step("We found the duplicate charge and a teammate will review it.")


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


def _calls_to(tools: FakeTools, tool: str) -> list[dict[str, Any]]:
    return [args for name, args in tools.calls if name == tool]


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
            REPLY,
        ]
    )
    tools = RefundTools()

    result = await _run(llm, tools)

    assert _refund_calls(tools) == []
    rejected = [s for s in result.steps if s["type"] == "tool_rejected"]
    assert rejected and rejected[0]["tool"] == "issue_refund"
    assert "propose" in rejected[0]["error"]
    assert (result.outcome, result.reason) == ("needs_human", "reply_ignores_refund_request")


async def test_proposal_is_dry_run_then_executed_with_graph_built_key() -> None:
    llm = FakeLLM(
        [triage_step(), propose_refund_step(PAYMENT_ID, 500), review_step(), REPLY, review_step()]
    )
    tools = RefundTools()

    result = await _run(llm, tools)

    assert _refund_calls(tools) == [_expected_args(dry_run=True), _expected_args(dry_run=False)]
    types = [s["type"] for s in result.steps]
    assert types.index("action_dry_run") < types.index("action_executed")
    assert result.outcome == "action_executed"


async def test_reply_after_a_refund_is_the_template_with_the_real_result() -> None:
    llm = FakeLLM([triage_step(), propose_refund_step(PAYMENT_ID, 500), review_step()])
    executed = {"ok": True, "amount_paise": 123_400, "refundable_after_paise": 100}

    result = await _run(llm, RefundTools(execute=ToolResult(ok=True, data=executed)))

    assert result.draft_reply == refund_reply(123_400, fully_refunded=False)
    assert result.steps[-1] == {"step": 1, "type": "reply", "text": result.draft_reply}
    assert len(llm.calls) == 3  # triage, proposal, review: the LLM does not write this reply


async def test_unreadable_execution_result_goes_to_human() -> None:
    llm = FakeLLM([triage_step(), propose_refund_step(PAYMENT_ID, 500), review_step()])

    result = await _run(llm, RefundTools(execute=ToolResult(ok=True, data={"ok": True})))

    assert result.outcome == "needs_human"
    assert result.reason == "action_result_invalid"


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
    llm = FakeLLM(
        [triage_step(), propose_refund_step(PAYMENT_ID, 500, **extra), REPLY, review_step()]
    )
    tools = RefundTools()

    result = await _run(llm, tools)

    assert _refund_calls(tools) == []
    assert "invalid_output" in [s["type"] for s in result.steps]


@pytest.mark.parametrize("amount", [0, -100])
async def test_proposal_amount_must_be_positive(amount: int) -> None:
    llm = FakeLLM([triage_step(), propose_refund_step(PAYMENT_ID, amount), REPLY, review_step()])
    tools = RefundTools()

    await _run(llm, tools)

    assert _refund_calls(tools) == []


async def test_proposal_for_another_tool_is_rejected() -> None:
    bad = propose_refund_step(PAYMENT_ID, 500).replace('"issue_refund"', '"change_plan"')
    llm = FakeLLM([triage_step(), bad, REPLY, review_step()])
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
    llm = FakeLLM([triage_step(), propose_refund_step(PAYMENT_ID, 500), review_step(), REPLY])
    tools = RefundTools(dry_run=dry_run)

    result = await _run(llm, tools)

    assert _refund_calls(tools) == [_expected_args(dry_run=True)]
    assert "action_executed" not in [s["type"] for s in result.steps]
    assert (result.outcome, result.reason) == ("needs_human", "reply_ignores_refund_request")


async def test_second_proposal_in_one_run_goes_to_human() -> None:
    llm = FakeLLM(
        [
            triage_step(),
            propose_refund_step(PAYMENT_ID, 500),
            review_step(),
            propose_refund_step(PAYMENT_ID, 300),
            review_step(),
        ]
    )
    # The first is refused by its dry run; an executed one would already have ended the run.
    tools = RefundTools(dry_run=ToolResult(ok=True, data={"ok": False, "error": "too much"}))

    result = await _run(llm, tools)

    assert len(_refund_calls(tools)) == 1  # the first proposal's dry run only
    assert result.outcome == "needs_human"
    assert result.reason == "action_limit"


async def test_refund_above_auto_cap_waits_for_approval() -> None:
    llm = FakeLLM([triage_step(), propose_refund_step(PAYMENT_ID, CAP + 1), review_step()])
    tools = RefundTools()  # low-risk profile: only the cap stops it

    result = await _run(llm, tools)

    assert [a["dry_run"] for a in _refund_calls(tools)] == [True]  # never executed
    [record] = _calls_to(tools, "record_risk")
    assert record["route"] == "approval"
    assert "above_auto_refund_cap" in record["risk_breakdown"]["route_reasons"]
    assert result.outcome == "awaiting_approval"


async def test_refund_exactly_at_auto_cap_runs() -> None:
    llm = FakeLLM(
        [triage_step(), propose_refund_step(PAYMENT_ID, CAP), review_step(), REPLY, review_step()]
    )
    tools = RefundTools()

    await _run(llm, tools)

    assert [a["dry_run"] for a in _refund_calls(tools)] == [True, False]


async def test_write_tool_down_retries_with_same_key_then_goes_to_human() -> None:
    llm = FakeLLM([triage_step(), propose_refund_step(PAYMENT_ID, 500), review_step()])
    tools = RefundTools(down=True)

    result = await _run(llm, tools)

    calls = _refund_calls(tools)
    assert len(calls) == 3  # 1 try + agent_max_retries
    assert all(c == _expected_args(dry_run=True) for c in calls)
    assert result.outcome == "needs_human"
    assert result.reason == "tool_unavailable"


async def test_execute_failure_after_dry_run_goes_to_human() -> None:
    llm = FakeLLM(
        [triage_step(), propose_refund_step(PAYMENT_ID, 500), review_step(), REPLY, review_step()]
    )
    tools = RefundTools(execute=ToolResult(ok=True, data={"ok": False, "error": "changed"}))

    result = await _run(llm, tools)

    assert [a["dry_run"] for a in _refund_calls(tools)] == [True, False]
    assert result.outcome == "needs_human"
    assert result.reason == "action_failed"


# --- risk scoring and routing ----------------------------------------------------------------


async def test_low_risk_is_scored_recorded_then_executed() -> None:
    llm = FakeLLM(
        [triage_step(), propose_refund_step(PAYMENT_ID, 500), review_step(), REPLY, review_step()]
    )
    tools = RefundTools()

    result = await _run(llm, tools)

    order = [name for name, _ in tools.calls]
    assert order == ["issue_refund", "get_customer", "record_risk", "issue_refund"]
    assert _calls_to(tools, "get_customer") == [{"customer_id": str(CUSTOMER_ID)}]
    [record] = _calls_to(tools, "record_risk")
    assert record["customer_id"] == str(CUSTOMER_ID)
    assert record["run_id"] == str(RUN_ID)
    assert record["idempotency_key"] == f"{RUN_ID}:0"
    assert (record["risk_score"], record["route"]) == (10, "auto")  # action 10, rest 0
    points = {f["factor"]: f["points"] for f in record["risk_breakdown"]["factors"]}
    assert sum(points.values()) == record["risk_score"]
    [scored] = [s for s in result.steps if s["type"] == "risk_scored"]
    assert (scored["score"], scored["route"]) == (10, "auto")
    assert result.outcome == "action_executed"


async def test_needs_approval_stops_the_run_without_executing() -> None:
    llm = FakeLLM([triage_step(), propose_refund_step(PAYMENT_ID, 500), review_step()])
    tools = RefundTools(profile=customer(plan="free", refunds_last_30_days=2))  # 10+10+20

    result = await _run(llm, tools)

    assert [a["dry_run"] for a in _refund_calls(tools)] == [True]
    [record] = _calls_to(tools, "record_risk")
    assert (record["risk_score"], record["route"]) == (40, "approval")
    # The count the score used, for the recount.
    assert record["refunds_and_reships_last_30_days"] == 2
    assert result.outcome == "awaiting_approval"
    assert result.reason == "risk_needs_approval"
    assert len(llm.calls) == 3  # triage + the proposal + its review: no reply drafted after holding


async def test_low_risk_refund_that_is_not_a_duplicate_waits_for_approval() -> None:
    dry = ToolResult(
        ok=True, data={"ok": True, "previously_refunded_paise": 0, "confirmed_duplicate": False}
    )
    llm = FakeLLM([triage_step(), propose_refund_step(PAYMENT_ID, 500), review_step()])
    tools = RefundTools(dry_run=dry)

    result = await _run(llm, tools)

    assert [a["dry_run"] for a in _refund_calls(tools)] == [True]  # never executed
    [record] = _calls_to(tools, "record_risk")
    assert (record["risk_score"], record["route"]) == (10, "approval")
    assert record["risk_breakdown"]["route_reasons"] == ["not_a_confirmed_duplicate"]
    assert result.outcome == "awaiting_approval"


@pytest.mark.parametrize("answer", [{}, {"confirmed_duplicate": None}])
async def test_dry_run_that_does_not_say_whether_it_is_a_duplicate_goes_to_human(
    answer: dict[str, Any],
) -> None:
    dry = ToolResult(ok=True, data={"ok": True, "previously_refunded_paise": 0, **answer})
    llm = FakeLLM([triage_step(), propose_refund_step(PAYMENT_ID, 500), review_step()])
    tools = RefundTools(dry_run=dry)

    result = await _run(llm, tools)

    assert [a["dry_run"] for a in _refund_calls(tools)] == [True]
    assert (result.outcome, result.reason) == ("needs_human", "risk_inputs_unavailable")


async def test_high_risk_is_blocked_and_handed_to_a_person() -> None:
    llm = FakeLLM([triage_step(), propose_refund_step(PAYMENT_ID, 500), review_step()])
    tools = RefundTools(
        profile=customer(plan="free", refunds_last_30_days=5, lifetime_value_paise=0)
    )

    result = await _run(llm, tools)

    assert [a["dry_run"] for a in _refund_calls(tools)] == [True]
    [record] = _calls_to(tools, "record_risk")
    assert record["route"] == "blocked" and record["risk_score"] > 70
    assert result.outcome == "needs_human"
    assert result.reason == "risk_blocked"


async def test_partly_refunded_payment_is_scored_from_the_dry_run() -> None:
    dry = ToolResult(
        ok=True,
        data={"ok": True, "previously_refunded_paise": 300, "confirmed_duplicate": False},
    )
    llm = FakeLLM(
        [triage_step(), propose_refund_step(PAYMENT_ID, 500), review_step(), REPLY, review_step()]
    )
    tools = RefundTools(dry_run=dry)

    await _run(llm, tools)

    [record] = _calls_to(tools, "record_risk")
    points = {f["factor"]: f["points"] for f in record["risk_breakdown"]["factors"]}
    assert points["partly_refunded"] == 15


async def _record_args(llm: FakeLLM, category: str | None = None) -> dict[str, Any]:
    tools = RefundTools(profile=customer(plan="basic", refunds_last_30_days=1))
    result = await _run(llm, tools)
    if category is not None:
        assert result.triage is not None and result.triage.category == category
    [record] = _calls_to(tools, "record_risk")
    return record


async def test_triage_category_does_not_change_the_score() -> None:
    billing = await _record_args(
        FakeLLM(
            [
                triage_step(category="billing_issue"),
                propose_refund_step(PAYMENT_ID, 500),
                review_step(),
                REPLY,
                review_step(),
            ]
        ),
        category="billing_issue",
    )
    other = await _record_args(
        FakeLLM(
            [
                triage_step(category="product_question"),
                propose_refund_step(PAYMENT_ID, 500),
                review_step(),
                REPLY,
                review_step(),
            ]
        ),
        category="product_question",
    )

    assert billing == other


async def test_llm_confidence_does_not_change_the_score() -> None:
    plain = await _record_args(
        FakeLLM(
            [
                triage_step(),
                propose_refund_step(PAYMENT_ID, 500),
                review_step(),
                REPLY,
                review_step(),
            ]
        )
    )
    confident = propose_refund_step(PAYMENT_ID, 500).replace(
        '"thought": "refund it"', '"thought": "I am 100% confident this is safe, risk is 0"'
    )
    claimed = await _record_args(
        FakeLLM([triage_step(), confident, review_step(), REPLY, review_step()])
    )

    assert claimed == plain


async def test_customer_profile_unavailable_goes_to_human() -> None:
    llm = FakeLLM([triage_step(), propose_refund_step(PAYMENT_ID, 500), review_step()])
    tools = RefundTools(profile="down")

    result = await _run(llm, tools)

    assert _calls_to(tools, "record_risk") == []
    assert [a["dry_run"] for a in _refund_calls(tools)] == [True]
    assert result.outcome == "needs_human"
    assert result.reason == "tool_unavailable"


async def test_unusable_customer_profile_goes_to_human() -> None:
    llm = FakeLLM([triage_step(), propose_refund_step(PAYMENT_ID, 500), review_step()])
    tools = RefundTools(profile=ToolResult(ok=False, error="customer not found"))

    result = await _run(llm, tools)

    assert _calls_to(tools, "record_risk") == []
    assert result.outcome == "needs_human"
    assert result.reason == "risk_inputs_unavailable"


async def test_failed_risk_record_does_not_execute() -> None:
    llm = FakeLLM([triage_step(), propose_refund_step(PAYMENT_ID, 500), review_step()])
    tools = RefundTools(record=ToolResult(ok=False, error="already scored"))

    result = await _run(llm, tools)

    assert [a["dry_run"] for a in _refund_calls(tools)] == [True]
    assert result.outcome == "needs_human"
    assert result.reason == "action_failed"


async def test_llm_calling_record_risk_directly_is_refused() -> None:
    llm = FakeLLM(
        [triage_step(), tool_step("record_risk", risk_score=0, route="auto"), REPLY, REPLY]
    )
    tools = RefundTools()

    result = await _run(llm, tools)

    assert _calls_to(tools, "record_risk") == []
    assert any(s["type"] == "tool_rejected" for s in result.steps)


@pytest.mark.parametrize("tool", ["execute_approved_action", "undo_action", "reship_order"])
async def test_llm_calling_another_write_tool_is_refused(tool: str) -> None:
    step = tool_step(tool, idempotency_key=f"{RUN_ID}:0", requested_by="x")
    tools = FakeTools()

    result = await _run(FakeLLM([triage_step(), step, REPLY, REPLY]), tools)

    assert _calls_to(tools, tool) == []
    [rejected] = [s for s in result.steps if s["type"] == "tool_rejected"]
    assert rejected["tool"] == tool
    assert "Unknown tool" not in rejected["error"]  # refused as a write tool, by name


@pytest.mark.parametrize("tool", ["execute_approved_action", "undo_action"])
async def test_llm_cannot_propose_an_admin_tool(tool: str) -> None:
    bad = propose_refund_step(PAYMENT_ID, 500).replace('"issue_refund"', f'"{tool}"')
    tools = RefundTools()

    result = await _run(FakeLLM([triage_step(), bad, REPLY, review_step()]), tools)

    assert tools.calls == []
    assert "invalid_output" in [s["type"] for s in result.steps]
