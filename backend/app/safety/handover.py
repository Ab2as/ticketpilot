"""An order gets a refund or one reship, never both: what a refusal by that rule says.

Such a refusal ends the run: a person takes the ticket, and the model gets no chance to tell the
customer that they are not eligible. The MCP server returns the message and stores it in
actions.error; the agent graph and the admin API turn it into the run's reason.
"""

from typing import Literal

HandoverReason = Literal["order_already_refunded", "order_already_reshipped"]

ORDER_REFUNDED = "this order already has a refund, so a person must decide on a reship"
ORDER_RESHIPPED = "this order was already reshipped, so a person must decide what to do next"

HANDOVER_REASONS: dict[str, HandoverReason] = {
    ORDER_REFUNDED: "order_already_refunded",
    ORDER_RESHIPPED: "order_already_reshipped",
}


def handover_reason_for(error: str | None) -> HandoverReason | None:
    return HANDOVER_REASONS.get(error or "")
