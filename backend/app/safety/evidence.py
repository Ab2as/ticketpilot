"""What a reply must rest on, checked in code before the reviewer sees it.

Pure code over the steps of a run. Both rules only send a reply back or hand the ticket to a
person. The triage category is a model's answer, so it may add one of these checks but never
replaces another.
"""

from typing import Any

from app.models.enums import ShipmentStatus, TicketCategory

EVIDENCE_TOOLS: dict[TicketCategory, str] = {
    TicketCategory.DELIVERY_ISSUE: "get_shipment",
    TicketCategory.BILLING_ISSUE: "get_payments",
    TicketCategory.PRODUCT_QUESTION: "search_kb",
}
_PROBLEMS = (ShipmentStatus.LOST.value, ShipmentStatus.DELAYED.value)


def missing_evidence(category: TicketCategory, steps: list[dict[str, Any]]) -> str | None:
    """The tool a reply on such a ticket needs a successful result of, if the run has none.

    get_shipment only accepts an order that the run has seen (require_seen_ids), and the MCP
    server only this customer's.
    """
    tool = EVIDENCE_TOOLS.get(category)
    if tool is None or _results(tool, steps):
        return None
    return tool


def shows_shipment_problem(steps: list[dict[str, Any]]) -> bool:
    """Whether a tool result of the run shows a lost or delayed shipment, for any order."""
    statuses = [data.get("status") for data in _results("get_shipment", steps)]
    for data in _results("get_orders", steps):
        orders = data.get("orders")
        if isinstance(orders, list):
            statuses += [o.get("shipment_status") for o in orders if isinstance(o, dict)]
    return any(status in _PROBLEMS for status in statuses)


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
