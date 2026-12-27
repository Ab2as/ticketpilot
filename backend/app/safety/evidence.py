"""What a reply must rest on, checked in code before the reviewer sees it.

Pure code over the steps of a run. The rules only send a reply back or hand the ticket to a
person. The triage category is a model's answer, so it may add one of these checks but never
replaces another.
"""

from typing import Any

from app.models.enums import OrderStatus, PaymentStatus, ShipmentStatus, TicketCategory

EVIDENCE_TOOLS: dict[TicketCategory, str] = {
    TicketCategory.DELIVERY_ISSUE: "get_shipment",
    TicketCategory.BILLING_ISSUE: "get_payments",
    TicketCategory.PRODUCT_QUESTION: "search_kb",
}
# What get_orders of the MCP server uses when the model gives no limit.
DEFAULT_ORDER_LIMIT = 10
_NOT_SHIPPED = (OrderStatus.PENDING.value, OrderStatus.PAID.value)
_NOT_CHARGED = (PaymentStatus.FAILED.value, PaymentStatus.PENDING.value)
_PROBLEMS = (ShipmentStatus.LOST.value, ShipmentStatus.DELAYED.value)


def missing_evidence(category: TicketCategory, steps: list[dict[str, Any]]) -> str | None:
    """The tool a reply on such a ticket needs a successful result of, if the run has none.

    get_shipment only accepts an order that the run has seen (require_seen_ids), and the MCP
    server only this customer's. It has no answer for an order that has not left yet, so for the
    newest order get_orders is enough to say that.
    """
    tool = EVIDENCE_TOOLS.get(category)
    if tool is None or _results(tool, steps):
        return None
    if category == TicketCategory.DELIVERY_ISSUE and _newest_order_not_shipped(steps):
        return None
    return tool


def _newest_order_not_shipped(steps: list[dict[str, Any]]) -> bool:
    """Whether a complete get_orders list says that the newest order, its first, has yet to leave.

    A list as long as its limit may leave out an older order, perhaps a lost one.
    """
    limit = DEFAULT_ORDER_LIMIT
    for step in steps:
        if step["type"] == "tool_call" and step["tool"] == "get_orders":
            limit = step["args"].get("limit", DEFAULT_ORDER_LIMIT)
        for orders in _order_lists([step]):
            if (
                0 < len(orders) < limit
                and orders[0].get("status") in _NOT_SHIPPED
                and "shipment_status" in orders[0]
                and orders[0]["shipment_status"] is None
            ):
                return True
    return False


def shows_shipment_problem(steps: list[dict[str, Any]]) -> bool:
    """Whether a tool result of the run shows a lost or delayed shipment, for any order.

    A fully refunded order is settled and does not count.
    """
    orders = [order for listed in _order_lists(steps) for order in listed]
    settled = [o.get("id") for o in orders if o.get("fully_refunded") is True]
    shipments = [(o.get("id"), o.get("shipment_status")) for o in orders]
    shipments += [(s.get("order_id"), s.get("status")) for s in _results("get_shipment", steps)]
    return any(status in _PROBLEMS and order not in settled for order, status in shipments)


def shows_nothing_to_refund(steps: list[dict[str, Any]]) -> bool:
    """Whether the run proves that the customer has no payment left to refund.

    It takes a complete list for the customer, not for one order, and no open payment in any
    result. Failed and pending payments took no money and do not count.
    """
    statuses, complete = _charged(steps)
    return complete and all(status == PaymentStatus.REFUNDED.value for status in statuses)


def shows_all_refunded(steps: list[dict[str, Any]]) -> bool:
    """Whether the run proves that the customer paid and got all of it back.

    A reply does not say in a checkable way which order it means, and the model may have looked
    at the wrong one, so this is about all their payments.
    """
    return bool(_charged(steps)[0]) and shows_nothing_to_refund(steps)


def _charged(steps: list[dict[str, Any]]) -> tuple[list[Any], bool]:
    """The status of every payment seen that took money, and whether any list was complete."""
    statuses: list[Any] = []
    complete = False
    one_order = False
    for step in steps:
        if step["type"] == "tool_call" and step["tool"] == "get_payments":
            one_order = step["args"].get("order_id") is not None
        for data in _results("get_payments", [step]):
            payments = data.get("payments")
            if not isinstance(payments, list):
                continue
            statuses += [p.get("status") for p in payments if isinstance(p, dict)]
            complete = complete or (data.get("has_more") is False and not one_order)
    return [status for status in statuses if status not in _NOT_CHARGED], complete


def _order_lists(steps: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """The orders of each get_orders result, in its order."""
    found = [data.get("orders") for data in _results("get_orders", steps)]
    return [
        [o for o in orders if isinstance(o, dict)] for orders in found if isinstance(orders, list)
    ]


def _results(tool: str, steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The data of the tool's successful results."""
    return [
        step["data"]
        for step in steps
        if step["type"] == "tool_result"
        and step["tool"] == tool
        and step["ok"]
        and isinstance(step.get("data"), dict)
    ]
