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


def _order(order_id: str, shipment: str | None, **fields: Any) -> dict[str, Any]:
    return {"id": order_id, "shipment_status": shipment, "fully_refunded": False, **fields}


@pytest.mark.parametrize("status", ["lost", "delayed"])
def test_a_fully_refunded_order_is_no_longer_a_problem(status: str) -> None:
    refunded = _result("get_orders", {"orders": [_order("a", status, fully_refunded=True)]})
    shipment = _result("get_shipment", {"order_id": "a", "status": status})
    other = _result("get_shipment", {"order_id": "b", "status": status})

    assert shows_shipment_problem([refunded, shipment]) is False
    assert shows_shipment_problem([refunded, shipment, other]) is True


@pytest.mark.parametrize("flag", [False, None, "yes"])
def test_only_a_true_flag_settles_a_lost_order(flag: Any) -> None:
    orders = {"orders": [_order("a", "lost", fully_refunded=flag)]}

    assert shows_shipment_problem([_result("get_orders", orders)]) is True


UNSHIPPED = _order("new", None, status="paid")
OLD = _order("old", "in_transit", status="shipped")


@pytest.mark.parametrize(
    ("orders", "args", "enough"),
    [
        ([UNSHIPPED, OLD], {}, True),
        ([{**UNSHIPPED, "status": "pending"}], {"limit": 5}, True),
        # The list was cut off: an older order may be the lost one.
        ([UNSHIPPED], {"limit": 1}, False),
        ([UNSHIPPED, OLD], {"limit": 2}, False),
        ([UNSHIPPED] * 10, {}, False),
        ([{**UNSHIPPED, "status": "cancelled"}, OLD], {}, False),
        ([OLD, UNSHIPPED], {}, False),
        ([], {}, False),
        ([{"id": "new", "status": "paid"}], {}, False),  # the field is missing, not empty
        (None, {}, False),
    ],
)
def test_the_newest_order_not_shipped_yet_is_delivery_evidence(
    orders: Any, args: dict[str, Any], enough: bool
) -> None:
    steps = [
        {"type": "tool_call", "tool": "get_orders", "args": args},
        _result("get_orders", {"orders": orders}),
    ]

    missing = missing_evidence(TicketCategory.DELIVERY_ISSUE, steps)

    assert missing == (None if enough else "get_shipment")
    assert missing_evidence(TicketCategory.BILLING_ISSUE, steps) == "get_payments"
