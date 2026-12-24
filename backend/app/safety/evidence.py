"""What a reply must rest on, checked in code before the reviewer sees it.

Pure code over the steps of a run. Both rules only send a reply back or hand the ticket to a
person. The triage category is a model's answer, so it may add one of these checks but never
replaces another.
"""

from typing import Any

from app.models.enums import OrderStatus, ShipmentStatus, TicketCategory

EVIDENCE_TOOLS: dict[TicketCategory, str] = {
    TicketCategory.DELIVERY_ISSUE: "get_shipment",
    TicketCategory.BILLING_ISSUE: "get_payments",
    TicketCategory.PRODUCT_QUESTION: "search_kb",
}
# What get_orders of the MCP server uses when the model gives no limit.
DEFAULT_ORDER_LIMIT = 10
_NOT_SHIPPED = (OrderStatus.PENDING.value, OrderStatus.PAID.value)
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
