"""What a reply must rest on: pure code over the steps of a run."""

from typing import Any

import pytest

from app.models.enums import ShipmentStatus, TicketCategory
from app.safety.evidence import missing_evidence, shows_shipment_problem


def _result(tool: str, data: Any = None, ok: bool = True) -> dict[str, Any]:
    return {"type": "tool_result", "tool": tool, "ok": ok, "data": data or {}}


NEEDED = {
    TicketCategory.DELIVERY_ISSUE: "get_shipment",
    TicketCategory.BILLING_ISSUE: "get_payments",
    TicketCategory.PRODUCT_QUESTION: "search_kb",
}


@pytest.mark.parametrize("category", list(TicketCategory))
def test_each_category_needs_its_own_tool(category: TicketCategory) -> None:
    needed = NEEDED.get(category)

    assert missing_evidence(category, []) == needed
    if needed:
        assert missing_evidence(category, [_result(needed)]) is None


@pytest.mark.parametrize(("category", "tool"), NEEDED.items())
def test_a_failed_other_or_unanswered_call_is_no_evidence(
    category: TicketCategory, tool: str
) -> None:
    steps = [
        _result("get_customer"),
        _result("get_orders"),
        {"type": "tool_call", "tool": tool, "args": {}},
        {"type": "tool_rejected", "tool": tool, "error": "x"},
        {"type": "tool_result", "tool": tool, "ok": False, "error": "no shipment"},
    ]

    assert missing_evidence(category, steps) == tool


@pytest.mark.parametrize("status", [None, *ShipmentStatus])
def test_only_lost_and_delayed_are_shipment_problems(status: str | None) -> None:
    problem = status in ("lost", "delayed")
    orders = {"orders": [{"id": "a", "shipment_status": "delivered"}, {"shipment_status": status}]}

    assert shows_shipment_problem([_result("get_orders", orders)]) is problem
    assert shows_shipment_problem([_result("get_shipment", {"status": status})]) is problem


@pytest.mark.parametrize(
    "steps",
    [
        [],
        [_result("get_shipment", {"status": "lost"}, ok=False)],
        [_result("get_orders", {"orders": [{"status": "lost"}, "lost"]})],
        [_result("get_orders", {"orders": None})],
        [_result("get_shipment", ["lost"])],
        [_result("search_kb", {"status": "lost"})],
        [{"type": "tool_call", "tool": "get_shipment", "args": {"status": "lost"}}],
    ],
)
def test_other_or_unreadable_results_show_no_problem(steps: list[dict[str, Any]]) -> None:
    assert shows_shipment_problem(steps) is False
