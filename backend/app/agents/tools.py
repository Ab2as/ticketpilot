"""The read-only MCP tools the agent may call, and how their arguments are built.

The LLM chooses the tool and its arguments, except customer_id: that always comes from the
ticket record. Any customer_id in LLM output is dropped before validation.

Write tools are never callable by the LLM: it can only propose an action (see
app/agents/actions.py), and the graph decides whether to call the write tool.
"""

import uuid
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, StringConstraints


class _ToolArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GetCustomerArgs(_ToolArgs):
    pass


class GetOrdersArgs(_ToolArgs):
    limit: int = Field(default=10, ge=1, le=50)


class GetPaymentsArgs(_ToolArgs):
    order_id: uuid.UUID | None = None
    limit: int = Field(default=50, ge=1, le=100)


class GetShipmentArgs(_ToolArgs):
    order_id: uuid.UUID


class SearchKbArgs(_ToolArgs):
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]
    k: int = Field(default=5, ge=1, le=10)


# Limits match mcp_server/ticketpilot_mcp/schemas.py.
READ_TOOLS: dict[str, type[_ToolArgs]] = {
    "get_customer": GetCustomerArgs,
    "get_orders": GetOrdersArgs,
    "get_payments": GetPaymentsArgs,
    "get_shipment": GetShipmentArgs,
    "search_kb": SearchKbArgs,
}

# Write tools on the MCP server, never called on the LLM's request: the graph calls the first
# two, the admin API (app/agents/approvals.py) the other two.
WRITE_TOOLS: frozenset[str] = frozenset(
    {"issue_refund", "record_risk", "execute_approved_refund", "undo_refund"}
)


class ToolArgsError(ValueError):
    """The LLM asked for a tool that does not exist or gave invalid arguments."""


def build_tool_args(tool: str, llm_args: dict[str, Any], customer_id: uuid.UUID) -> dict[str, Any]:
    """Validate the LLM's arguments and inject the ticket owner's customer_id."""
    if tool in WRITE_TOOLS:
        raise ToolArgsError(
            f"{tool} is an action, not a tool you can call. Propose it instead "
            '("action": "propose").'
        )
    model = READ_TOOLS.get(tool)
    if model is None:
        raise ToolArgsError(f"Unknown tool {tool!r}. Allowed: {', '.join(READ_TOOLS)}.")
    args = {k: v for k, v in llm_args.items() if k != "customer_id"}
    try:
        validated = model.model_validate(args)
    except ValueError as exc:
        raise ToolArgsError(f"Invalid arguments for {tool}: {exc}") from exc
    return {
        "customer_id": str(customer_id),
        **validated.model_dump(mode="json", exclude_unset=True),
    }
