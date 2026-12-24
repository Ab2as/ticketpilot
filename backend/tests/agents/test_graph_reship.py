"""A reship in the graph: the same steps as a refund (test_graph_actions.py), its own facts."""

import uuid
from typing import Any

import pytest

from app.agents.graph import AgentResult, TicketContext, run_resolver
from app.agents.mcp_client import ToolResult
from app.agents.replies import NEEDS_HUMAN_REPLY, reship_reply
from app.core.config import Settings
from tests.agents.fakes import (
    FakeLLM,
    FakeTools,
    RefundTools,
    customer,
    propose_refund_step,
    propose_reship_step,
    reply_step,
    reship_tools,
    review_step,
    tool_step,
    triage_step,
)

CUSTOMER_ID = uuid.UUID("11111111-1111-4111-8111-111111111111")
ORDER_ID = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
PAYMENT_ID = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
RUN_ID = uuid.UUID("44444444-4444-4444-8444-444444444444")
CAP = 200_000
ORDERS = ToolResult(ok=True, data={"orders": [{"id": ORDER_ID}]})
PAYMENTS = ToolResult(ok=True, data={"payments": [{"id": PAYMENT_ID, "order_id": ORDER_ID}]})


async def _run(llm: FakeLLM, tools: FakeTools) -> AgentResult:
    tools._responses |= {"get_orders": ORDERS, "get_payments": PAYMENTS}
    ticket = TicketContext(
        ticket_id=uuid.uuid4(), customer_id=CUSTOMER_ID, subject="Lost", body="Where is it?"
    )
    settings = Settings(
        database_url="postgresql+asyncpg://unused/unused",
        agent_retry_backoff_seconds=0,
        agent_auto_refund_cap_paise=CAP,
    )
    return await run_resolver(ticket, llm=llm, tools=tools, settings=settings, run_id=RUN_ID)


def _reship_llm(*after: str | Exception, proposal: str | None = None) -> FakeLLM:
    proposal = proposal or propose_reship_step(ORDER_ID)
    return FakeLLM([triage_step(), tool_step("get_orders"), proposal, review_step(), *after])


def _calls(tools: FakeTools, tool: str = "reship_order") -> list[dict[str, Any]]:
    return [args for name, args in tools.calls if name == tool]


async def test_a_lost_order_is_dry_run_scored_and_reshipped() -> None:
    tools = reship_tools()

    result = await _run(_reship_llm(), tools)

    expected = {
        "customer_id": str(CUSTOMER_ID),
        "run_id": str(RUN_ID),
        "idempotency_key": f"{RUN_ID}:0",
        "order_id": ORDER_ID,
        "reason": "Lost by the carrier",
    }
    assert _calls(tools) == [{**expected, "dry_run": True}, {**expected, "dry_run": False}]
    [record] = _calls(tools, "record_risk")
    assert (record["risk_score"], record["route"]) == (10, "auto")
    assert result.outcome == "action_executed"
    assert result.draft_reply == reship_reply()


@pytest.mark.parametrize(
    ("dry", "reasons"),
    [
        ({"confirmed_lost": False}, ["not_confirmed_lost"]),
        ({"has_other_orders": True}, ["customer_has_other_orders"]),
        ({"amount_paise": CAP + 1}, ["above_auto_refund_cap"]),
    ],
)
async def test_delayed_or_above_the_cap_waits_for_approval(
    dry: dict[str, Any], reasons: list[str]
) -> None:
    tools = reship_tools(dry)

    result = await _run(_reship_llm(), tools)

    assert [c["dry_run"] for c in _calls(tools)] == [True]
    [record] = _calls(tools, "record_risk")
    assert record["risk_breakdown"]["route_reasons"] == reasons
    assert result.outcome == "awaiting_approval"


async def test_earlier_reships_count_like_refunds() -> None:
    profile = customer(refunds_last_30_days=1, reships_last_30_days=2)
    tools = reship_tools(profile=profile)

    result = await _run(_reship_llm(), tools)

    [record] = _calls(tools, "record_risk")
    assert record["refunds_and_reships_last_30_days"] == 3
    assert record["risk_score"] == 40
    assert result.outcome == "awaiting_approval"


@pytest.mark.parametrize(
    "dry", [{"confirmed_lost": None}, {"has_other_orders": None}, {"amount_paise": None}]
)
async def test_a_dry_run_without_the_facts_goes_to_a_person(dry: dict[str, Any]) -> None:
    result = await _run(_reship_llm(), reship_tools(dry))

    assert (result.outcome, result.reason) == ("needs_human", "risk_inputs_unavailable")


async def test_an_unreadable_execution_result_goes_to_a_person() -> None:
    result = await _run(_reship_llm(), reship_tools(execute={"ok": True}))

    assert (result.outcome, result.reason) == ("needs_human", "action_result_invalid")


@pytest.mark.parametrize("extra", [{"amount_paise": 1}, {"customer_id": "x"}, {"dry_run": False}])
async def test_the_model_can_set_only_the_order_and_the_reason(extra: dict[str, Any]) -> None:
    tools = reship_tools()
    bad = propose_reship_step(ORDER_ID, **extra)
    llm = FakeLLM(
        [triage_step(), tool_step("get_orders"), bad, reply_step("Hello."), review_step()]
    )

    result = await _run(llm, tools)

    assert _calls(tools) == []
    assert "invalid_output" in [s["type"] for s in result.steps]


async def test_an_order_id_the_run_never_saw_is_refused() -> None:
    tools = reship_tools()
    llm = FakeLLM([triage_step(), propose_reship_step(ORDER_ID), reply_step("Hi."), review_step()])

    result = await _run(llm, tools)

    assert _calls(tools) == []
    assert "proposal_rejected" in [s["type"] for s in result.steps]


# --- the refund/reship rule ends the run with a person -----------------------------------------


@pytest.mark.parametrize("dry_run", [True, False], ids=["dry run", "execution"])
@pytest.mark.parametrize("reason", ["order_already_refunded", "order_already_reshipped"])
@pytest.mark.parametrize("action", ["issue_refund", "reship_order"])
async def test_refund_and_reship_conflict_goes_to_a_person_without_another_model_call(
    action: str, reason: str, dry_run: bool
) -> None:
    refusal = {"ok": False, "error": "a person must decide", "handover_reason": reason}
    if action == "reship_order":
        tools = reship_tools(refusal) if dry_run else reship_tools(execute=refusal)
        llm = _reship_llm()
    else:
        answer = ToolResult(ok=True, data=refusal)
        tools = RefundTools(dry_run=answer) if dry_run else RefundTools(execute=answer)
        llm = FakeLLM(
            [
                triage_step(),
                tool_step("get_payments"),
                propose_refund_step(PAYMENT_ID, 500),
                review_step(),
            ]
        )

    result = await _run(llm, tools)  # one more LLM call would exhaust the script and raise

    assert (result.outcome, result.reason) == ("needs_human", reason)
    # Fixed text: the customer is never told that they are not eligible.
    assert result.draft_reply == NEEDS_HUMAN_REPLY
    assert not any(s["type"] == "reply" for s in result.steps)


async def test_an_unknown_handover_reason_still_goes_to_a_person() -> None:
    refusal = {"ok": False, "error": "x", "handover_reason": "you are not eligible"}

    result = await _run(_reship_llm(), reship_tools(refusal))

    assert (result.outcome, result.reason) == ("needs_human", "action_failed")


async def test_other_refusals_go_back_to_the_model() -> None:
    tools = reship_tools({"ok": False, "error": "not lost or delayed", "handover_reason": None})
    llm = _reship_llm(reply_step("The parcel is in transit."), review_step())

    result = await _run(llm, tools)

    assert result.outcome == "replied"
    assert "not lost or delayed" in llm.calls[4][-1].content


DENIAL = reply_step("This order was already refunded, so you are not eligible for a replacement.")


async def test_a_reply_that_denies_eligibility_is_sent_back_then_goes_to_a_person() -> None:
    llm = FakeLLM([triage_step(), DENIAL, DENIAL])

    result = await _run(llm, reship_tools())

    assert (result.outcome, result.reason) == ("needs_human", "reply_denies_eligibility")
    assert result.draft_reply == NEEDS_HUMAN_REPLY
    assert "eligible" in llm.calls[2][-1].content


async def test_a_corrected_reply_is_accepted() -> None:
    llm = FakeLLM(
        [triage_step(), DENIAL, reply_step("A teammate will look into it."), review_step()]
    )

    result = await _run(llm, reship_tools())

    assert result.outcome == "replied"


async def test_the_reviewer_gets_the_rules_of_what_it_reviews() -> None:
    llm = _reship_llm()
    await _run(llm, reship_tools())
    reship = llm.calls[3][0].content
    llm = FakeLLM(
        [
            triage_step(),
            tool_step("get_payments"),
            propose_refund_step(PAYMENT_ID, 500),
            review_step(),
        ]
    )
    await _run(llm, RefundTools())
    refund = llm.calls[3][0].content

    assert "a proposed reship" in reship and "a proposed refund" not in reship
    assert "a proposed refund" in refund and "a proposed reship" not in refund
