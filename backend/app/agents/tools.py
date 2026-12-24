"""The read-only MCP tools the agent may call, and how their arguments are built.

The LLM chooses the tool and its arguments, except customer_id: that always comes from the
ticket record. Any customer_id in LLM output is dropped before validation.

Write tools are never callable by the LLM: it can only propose an action (see
app/agents/actions.py), and the graph decides whether to call the write tool.
"""

import uuid
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from app.agents.llm_calls import clean_name, describe_problems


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
# three, the admin API (app/agents/approvals.py) the other two.
WRITE_TOOLS: frozenset[str] = frozenset(
    {"issue_refund", "reship_order", "record_risk", "execute_approved_action", "undo_action"}
)


# Where each id may come from: tool -> (list in its result, field of each item).
_ID_SOURCES: dict[str, dict[str, tuple[str, str]]] = {
    "order_id": {"get_orders": ("orders", "id"), "get_payments": ("payments", "order_id")},
    "payment_id": {"get_payments": ("payments", "id")},
}


class ToolArgsError(ValueError):
    """The LLM asked for a tool that does not exist or gave arguments it may not use.

    The message goes back to the LLM and into the run's steps, so it never repeats the LLM's
    own text except for cleaned, shortened names.
    """


def build_tool_args(tool: str, llm_args: dict[str, Any], customer_id: uuid.UUID) -> dict[str, Any]:
    """Validate the LLM's arguments and inject the ticket owner's customer_id."""
    if tool in WRITE_TOOLS:
        raise ToolArgsError(
            f"{tool} is an action, not a tool you can call. Propose it instead "
            '("action": "propose").'
        )
    model = READ_TOOLS.get(tool)
    if model is None:
        raise ToolArgsError(f"Unknown tool '{clean_name(tool)}'. Allowed: {', '.join(READ_TOOLS)}.")
    args = {k: v for k, v in llm_args.items() if k != "customer_id"}
    try:
        validated = model.model_validate(args)
    except ValidationError as exc:
        raise ToolArgsError(f"Invalid arguments for {tool}: {describe_problems(exc)}") from exc
    return {
        "customer_id": str(customer_id),
        **validated.model_dump(mode="json", exclude_unset=True),
    }


def _ids_in_results(field: str, steps: list[dict[str, Any]]) -> set[str]:
    """The ids of this kind in the run's successful tool results, from their own field only.

    Not a text search: an id inside an article or an item name does not count.
    """
    ids: set[str] = set()
    for step in steps:
        source = _ID_SOURCES[field].get(step.get("tool", ""))
        data = step.get("data")  # missing when the tool returned an error
        if step["type"] != "tool_result" or source is None or not isinstance(data, dict):
            continue
        list_name, id_name = source
        items = data.get(list_name)
        if isinstance(items, list):
            ids |= {str(i[id_name]) for i in items if isinstance(i, dict) and id_name in i}
    return ids


def require_seen_ids(values: dict[str, Any], steps: list[dict[str, Any]]) -> None:
    """Refuse an order_id or payment_id that no earlier tool result of this run contained.

    The MCP server already refuses other customers' ids; this stops guessed ones and ones
    copied from the ticket. values must be validated, so that ids are in their standard form.
    """
    for field, sources in _ID_SOURCES.items():
        value = values.get(field)
        if value is not None and value not in _ids_in_results(field, steps):
            raise ToolArgsError(
                f"this {field} is not in any tool result of this run. Never guess an id or take "
                f"it from the ticket: get it from {' or '.join(sources)} first."
            )
