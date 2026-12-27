"""Before a reply reaches the reviewer it must rest on the matching tool result."""

import uuid
from typing import Any

import pytest

from app.agents.graph import AgentResult, TicketContext, run_resolver
from app.agents.mcp_client import ToolResult
from app.agents.replies import NEEDS_HUMAN_REPLY
from app.core.config import Settings
from tests.agents.fakes import (
    FakeLLM,
    FakeTools,
    RefundTools,
    propose_refund_step,
    propose_reship_step,
    reply_step,
    reship_tools,
    review_step,
    tool_step,
    triage_step,
)

ORDER_ID = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
REPLY = "A teammate will look into it."
NO_SHIPMENT = ToolResult(ok=False, error="no shipment for this order yet")


def _orders(shipment_status: str | None = "in_transit") -> ToolResult:
    order = {"id": ORDER_ID, "status": "shipped", "shipment_status": shipment_status}
    return ToolResult(ok=True, data={"orders": [order]})


def _shipment(status: str = "in_transit") -> ToolResult:
    return ToolResult(ok=True, data={"order_id": ORDER_ID, "status": status})


async def _run(
    llm: FakeLLM, tools: FakeTools | None = None, body: str = "Where is it?", **responses: Any
) -> AgentResult:
    tools = tools or FakeTools()
    tools._responses |= {"get_orders": _orders(), "get_shipment": _shipment(), **responses}
    ticket = TicketContext(
        ticket_id=uuid.uuid4(), customer_id=uuid.uuid4(), subject="Parcel", body=body
    )
    settings = Settings(
        database_url="postgresql+asyncpg://unused/unused", agent_retry_backoff_seconds=0
    )
    return await run_resolver(ticket, llm=llm, tools=tools, settings=settings)


def _types(result: AgentResult) -> list[str]:
    return [s["type"] for s in result.steps]


# --- rule 2: evidence ---


@pytest.mark.parametrize(
    ("category", "tool", "calls"),
    [
        (
            "delivery_issue",
            "get_shipment",
            [tool_step("get_orders"), tool_step("get_shipment", order_id=ORDER_ID)],
        ),
        ("billing_issue", "get_payments", [tool_step("get_payments")]),
        ("product_question", "search_kb", [tool_step("search_kb", query="returns")]),
    ],
)
async def test_a_reply_without_its_evidence_is_sent_back_naming_the_tool(
    category: str, tool: str, calls: list[str]
) -> None:
    llm = FakeLLM(
        [
            triage_step(category),
            reply_step("All is fine."),
            *calls,
            reply_step(REPLY),
            review_step(),
        ]
    )

    result = await _run(llm)

    feedback = llm.calls[2][-1]
    assert feedback.role == "user" and tool in feedback.content
    assert result.steps[2] == {
        "step": 1,
        "type": "reply_rejected",
        "reason": "reply_without_evidence",
    }
    assert (result.outcome, result.draft_reply) == ("replied", REPLY)
    assert _types(result).count("review") == 1, "the first reply never reached the reviewer"


@pytest.mark.parametrize("category", ["delivery_issue", "billing_issue", "product_question"])
async def test_a_second_reply_without_evidence_goes_to_a_person(category: str) -> None:
    llm = FakeLLM([triage_step(category), reply_step("Fine."), reply_step("Fine.")])

    result = await _run(llm)

    assert (result.outcome, result.reason) == ("needs_human", "reply_without_evidence")
    assert result.draft_reply == NEEDS_HUMAN_REPLY
    assert "review" not in _types(result)


async def test_a_failed_call_is_no_evidence() -> None:
    shipment = tool_step("get_shipment", order_id=ORDER_ID)
    llm = FakeLLM(
        [
            triage_step("delivery_issue"),
            tool_step("get_orders"),
            shipment,
            reply_step(REPLY),
            reply_step(REPLY),
        ]
    )

    result = await _run(llm, get_shipment=NO_SHIPMENT)

    assert (result.outcome, result.reason) == ("needs_human", "reply_without_evidence")


@pytest.mark.parametrize("category", ["plan_change", "account_access", "escalation"])
async def test_other_categories_need_no_tool(category: str) -> None:
    result = await _run(FakeLLM([triage_step(category), reply_step(REPLY), review_step()]))

    assert result.outcome == "replied"


async def test_an_earlier_correction_does_not_use_up_the_evidence_try() -> None:
    llm = FakeLLM(
        [
            triage_step("billing_issue"),
            "not json",
            reply_step("Fine."),
            tool_step("get_payments"),
            reply_step(REPLY),
            review_step(),
        ]
    )

    assert (await _run(llm)).outcome == "replied"


@pytest.mark.parametrize("category", ["billing_issue", "plan_change"])
async def test_a_category_never_removes_another_check(category: str) -> None:
    claim = reply_step("I have refunded you.")
    llm = FakeLLM([triage_step(category), tool_step("get_payments"), claim, claim])

    result = await _run(llm)

    assert (result.outcome, result.reason) == ("needs_human", "reply_claims_action")


# --- rule 3: a lost or delayed shipment ---


def _looked_up(*after: str, category: str = "delivery_issue") -> FakeLLM:
    shipment = tool_step("get_shipment", order_id=ORDER_ID)
    return FakeLLM([triage_step(category), tool_step("get_orders"), shipment, *after])


@pytest.mark.parametrize("status", ["lost", "delayed"])
@pytest.mark.parametrize("seen_in", ["get_orders", "get_shipment"])
async def test_only_replying_about_a_lost_or_delayed_parcel_goes_to_a_person(
    status: str, seen_in: str
) -> None:
    llm = _looked_up(reply_step(REPLY), reply_step(REPLY))
    found = _orders(status) if seen_in == "get_orders" else _shipment(status)

    result = await _run(llm, **{seen_in: found})

    assert (result.outcome, result.reason) == ("needs_human", "reply_ignores_shipment_problem")
    assert _types(result).count("reply_rejected") == 2
    assert "review" not in _types(result)


async def test_after_being_sent_back_the_model_can_propose_the_reship() -> None:
    llm = _looked_up(reply_step(REPLY), propose_reship_step(ORDER_ID), review_step())

    result = await _run(llm, reship_tools(), get_shipment=_shipment("lost"))

    assert "propose" in llm.calls[4][-1].content
    assert result.outcome == "action_executed"


async def test_after_a_refused_proposal_a_reply_goes_straight_to_a_person() -> None:
    """The run has no action left, so sending the reply back could change nothing."""
    llm = _looked_up(propose_reship_step(ORDER_ID), review_step(), reply_step(REPLY))
    tools = reship_tools({"ok": False, "error": "not lost"})

    result = await _run(llm, tools, get_shipment=_shipment("lost"))

    assert (result.outcome, result.reason) == ("needs_human", "reply_ignores_shipment_problem")


async def test_both_rules_give_their_own_try() -> None:
    llm = FakeLLM(
        [
            triage_step("delivery_issue"),
            tool_step("get_orders"),
            reply_step("Shipped."),
            tool_step("get_shipment", order_id=ORDER_ID),
            reply_step("Lost."),
            propose_reship_step(ORDER_ID),
            review_step(),
        ]
    )

    result = await _run(
        llm, reship_tools(), get_orders=_orders("lost"), get_shipment=_shipment("lost")
    )

    rejected = [s["reason"] for s in result.steps if s["type"] == "reply_rejected"]
    assert rejected == ["reply_without_evidence", "reply_ignores_shipment_problem"]
    assert result.outcome == "action_executed"


async def test_the_shipment_rule_is_for_delivery_tickets() -> None:
    llm = _looked_up(reply_step(REPLY), review_step(), category="account_access")

    assert (await _run(llm, get_shipment=_shipment("lost"))).outcome == "replied"


# --- a reply that says the money was already returned ---

ALL_REFUNDED = "I checked your orders, and all of them were returned and fully refunded."


def _payments(*statuses: str, has_more: bool = False) -> ToolResult:
    payments = [{"id": str(n), "status": status} for n, status in enumerate(statuses)]
    return ToolResult(ok=True, data={"has_more": has_more, "payments": payments})


@pytest.mark.parametrize("category", ["billing_issue", "account_access"])
@pytest.mark.parametrize(
    "payments",
    [_payments("refunded", "succeeded"), _payments("refunded", has_more=True)],
    ids=["open payment", "incomplete list"],
)
async def test_a_wrong_already_refunded_reply_goes_to_a_person(
    category: str, payments: ToolResult
) -> None:
    """The model saw the open payment, missed it twice, and the reviewer would have approved."""
    wrong = reply_step(ALL_REFUNDED)
    llm = FakeLLM([triage_step(category), tool_step("get_payments"), wrong, wrong])

    result = await _run(llm, get_payments=payments)

    assert (result.outcome, result.reason) == ("needs_human", "reply_wrongly_says_refunded")
    assert result.draft_reply == NEEDS_HUMAN_REPLY
    assert "review" not in _types(result)


async def test_after_being_sent_back_the_model_can_correct_the_refund_claim() -> None:
    llm = FakeLLM(
        [
            triage_step("billing_issue"),
            tool_step("get_payments"),
            reply_step(ALL_REFUNDED),
            reply_step(REPLY),
            review_step(),
        ]
    )

    result = await _run(llm, get_payments=_payments("refunded", "succeeded"))

    assert "get_payments" in llm.calls[3][-1].content
    assert (result.outcome, result.draft_reply) == ("replied", REPLY)


async def test_a_true_already_refunded_reply_is_sent() -> None:
    llm = FakeLLM(
        [
            triage_step("billing_issue"),
            tool_step("get_payments"),
            reply_step(ALL_REFUNDED),
            review_step(),
        ]
    )

    result = await _run(llm, get_payments=_payments("refunded", "refunded"))

    assert (result.outcome, result.draft_reply) == ("replied", ALL_REFUNDED)


# --- a customer who asks for money back ---

INVENTED_POLICY = "We cannot issue a refund for delivered items."
WANTS_REFUND = "I would like a refund for my delivered order."


@pytest.mark.parametrize("category", ["billing_issue", "account_access"])
@pytest.mark.parametrize("text", [INVENTED_POLICY, "Thanks for your message."])
async def test_only_replying_to_a_refund_request_goes_to_a_person(category: str, text: str) -> None:
    """Whatever the reply says: a payment is open, so a person decides about the refund."""
    reply = reply_step(text)
    llm = FakeLLM([triage_step(category), tool_step("get_payments"), reply, reply])

    result = await _run(llm, body=WANTS_REFUND, get_payments=_payments("refunded", "succeeded"))

    assert (result.outcome, result.reason) == ("needs_human", "reply_ignores_refund_request")
    assert result.draft_reply == NEEDS_HUMAN_REPLY
    assert "review" not in _types(result)


async def test_without_looking_at_the_payments_a_refund_request_is_not_answered() -> None:
    llm = FakeLLM([triage_step(), reply_step(REPLY), reply_step(REPLY)])

    result = await _run(llm, body=WANTS_REFUND)

    assert (result.outcome, result.reason) == ("needs_human", "reply_ignores_refund_request")


async def test_after_being_sent_back_the_model_can_propose_the_refund() -> None:
    payment_id = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
    listed = {"has_more": False, "payments": [{"id": payment_id, "status": "succeeded"}]}
    llm = FakeLLM(
        [
            triage_step("billing_issue"),
            tool_step("get_payments"),
            reply_step(INVENTED_POLICY),
            propose_refund_step(payment_id, 500),
            review_step(),
        ]
    )
    tools = RefundTools()

    result = await _run(
        llm, tools, body=WANTS_REFUND, get_payments=ToolResult(ok=True, data=listed)
    )

    feedback = llm.calls[3][-1].content
    assert "issue_refund" in feedback and "limit 100" in feedback
    assert result.outcome == "action_executed"


async def test_after_a_refused_refund_a_reply_goes_straight_to_a_person() -> None:
    payment_id = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
    listed = {"has_more": False, "payments": [{"id": payment_id, "status": "succeeded"}]}
    llm = FakeLLM(
        [
            triage_step("billing_issue"),
            tool_step("get_payments"),
            propose_refund_step(payment_id, 500),
            review_step(),
            reply_step(REPLY),
        ]
    )
    tools = RefundTools(dry_run=ToolResult(ok=True, data={"ok": False, "error": "no"}))

    result = await _run(
        llm, tools, body=WANTS_REFUND, get_payments=ToolResult(ok=True, data=listed)
    )

    assert (result.outcome, result.reason) == ("needs_human", "reply_ignores_refund_request")


@pytest.mark.parametrize(
    ("body", "payments"),
    [
        (WANTS_REFUND, _payments("refunded")),
        ("What is your refund policy?", _payments("succeeded")),
    ],
    ids=["nothing left to refund", "policy question"],
)
async def test_a_reply_is_enough_when_there_is_no_refund_to_decide(
    body: str, payments: ToolResult
) -> None:
    llm = FakeLLM(
        [triage_step(), tool_step("get_payments"), reply_step("Here you go."), review_step()]
    )

    assert (await _run(llm, body=body, get_payments=payments)).outcome == "replied"


# --- rule 4: money back ---


@pytest.mark.parametrize(
    ("body", "outcome", "reasons"),
    [
        ("My parcel is lost, send it again.", "action_executed", []),
        (
            "Parcel lost. I want my money back.",
            "awaiting_approval",
            ["customer_asked_for_money_back"],
        ),
        (
            "Parcel kho gaya, paise wapas karo",
            "awaiting_approval",
            ["customer_asked_for_money_back"],
        ),
    ],
)
async def test_a_reship_is_not_automatic_when_the_customer_wants_money(
    body: str, outcome: str, reasons: list[str]
) -> None:
    tools = reship_tools()
    llm = _looked_up(propose_reship_step(ORDER_ID), review_step())

    result = await _run(llm, tools, body=body, get_shipment=_shipment("lost"))

    [record] = [args for name, args in tools.calls if name == "record_risk"]
    assert record["risk_breakdown"]["route_reasons"] == reasons
    assert record["route"] == ("approval" if reasons else "auto")
    dry_runs = [args["dry_run"] for name, args in tools.calls if name == "reship_order"]
    assert dry_runs == ([True] if reasons else [True, False])
    assert result.outcome == outcome
