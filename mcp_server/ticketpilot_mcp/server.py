"""The TicketPilot MCP server: 5 read tools and 5 write tools over the fake business backend.

Run it with `ticketpilot-mcp` (streamable HTTP on MCP_HOST:MCP_PORT, path /mcp). Every
request needs `Authorization: Bearer <MCP_AUTH_TOKEN>`.

Every tool is scoped to the customer_id it is given. The server cannot know who owns the
ticket, so the agent graph must fill customer_id from the ticket, never from LLM output.

The LLM can propose an action but never call a write tool: issue_refund, reship_order and
record_risk are for the agent graph, execute_approved_action and undo_action for the admin API.
The last two take only the action's key and read the customer, amount and decision from the
database. Their logic starts in ticketpilot_mcp/actions.py.
"""

import json
import logging
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime
from typing import Annotated

import uvicorn
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from mcp_types import ToolAnnotations
from pydantic import Field
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from starlette.types import ASGIApp

from app.core.config import get_settings
from ticketpilot_mcp import actions, repository
from ticketpilot_mcp.actions import (
    RecordRiskOut,
    RequestedBy,
    RiskBreakdownIn,
    RiskRoute,
    UndoInput,
    UndoResultOut,
)
from ticketpilot_mcp.auth import AuthConfigError, BearerAuthMiddleware, require_auth_token
from ticketpilot_mcp.clock import now as clock_now
from ticketpilot_mcp.db import create_read_only_engine, create_write_engine
from ticketpilot_mcp.kb_search import FullTextKbSearcher, KbSearcher
from ticketpilot_mcp.kinds import ActionResultOut, IdempotencyKey, Reason
from ticketpilot_mcp.refunds import REFUND, AmountPaise, IssueRefundInput, RefundResultOut
from ticketpilot_mcp.reships import RESHIP, ReshipOrderInput, ReshipResultOut
from ticketpilot_mcp.schemas import (
    CustomerId,
    CustomerOut,
    GetCustomerInput,
    GetOrdersInput,
    GetPaymentsInput,
    GetShipmentInput,
    KbQuery,
    KbSearchOut,
    KbTopK,
    OrderId,
    OrderLimit,
    OrdersOut,
    PaymentLimit,
    PaymentsOut,
    SearchKbInput,
    ShipmentOut,
)

logger = logging.getLogger("ticketpilot_mcp")

READ_ONLY = ToolAnnotations(read_only_hint=True, idempotent_hint=True, open_world_hint=False)
WRITE = ToolAnnotations(
    read_only_hint=False, destructive_hint=True, idempotent_hint=True, open_world_hint=False
)


@contextmanager
def _logged(tool: str) -> Iterator[None]:
    """One JSON log line per call: tool name, outcome and duration. No arguments or results."""
    start = time.perf_counter()
    outcome = "ok"
    try:
        yield
    except ToolError:
        outcome = "tool_error"
        raise
    except Exception:
        outcome = "crash"
        raise
    finally:
        duration_ms = round((time.perf_counter() - start) * 1000, 1)
        logger.info(
            json.dumps({"event": "tool_call", "tool": tool, "outcome": outcome, "ms": duration_ms})
        )


def build_server(
    sessionmaker: async_sessionmaker[AsyncSession],
    kb_searcher: KbSearcher,
    *,
    write_sessionmaker: async_sessionmaker[AsyncSession],
    clock: Callable[[], datetime],
    auto_refund_cap_paise: int,
) -> MCPServer:
    """clock gives "now" for time-window fields; main() passes the clock module's now().

    sessionmaker is read-only; write_sessionmaker is used by the write tools and nothing else.
    auto_refund_cap_paise is the hard limit for refunds and reships that run without approval.
    """
    server: MCPServer = MCPServer(
        "ticketpilot",
        instructions="Customer data, help articles and support actions for one ticket's customer.",
    )

    @server.tool(annotations=READ_ONLY)
    async def get_customer(customer_id: CustomerId) -> CustomerOut:
        """Customer profile, plan, lifetime value and refund history. Money is in paise."""
        with _logged("get_customer"):
            async with sessionmaker() as session:
                params = GetCustomerInput(customer_id=customer_id)
                return await repository.get_customer(session, params, now=clock())

    @server.tool(annotations=READ_ONLY)
    async def get_orders(customer_id: CustomerId, limit: OrderLimit = 10) -> OrdersOut:
        """The customer's most recent orders, newest first, with items, shipment status and
        whether all the money paid was refunded.

        Money is in paise.
        """
        with _logged("get_orders"):
            async with sessionmaker() as session:
                params = GetOrdersInput(customer_id=customer_id, limit=limit)
                return await repository.get_orders(session, params)

    @server.tool(annotations=READ_ONLY)
    async def get_payments(
        customer_id: CustomerId, order_id: OrderId | None = None, limit: PaymentLimit = 50
    ) -> PaymentsOut:
        """Charges and refunds for the customer, optionally for one order, newest first.

        possible_duplicate marks a successful charge with another one for the same order and
        amount. Money is in paise.
        """
        with _logged("get_payments"):
            async with sessionmaker() as session:
                params = GetPaymentsInput(customer_id=customer_id, order_id=order_id, limit=limit)
                return await repository.get_payments(session, params)

    @server.tool(annotations=READ_ONLY)
    async def get_shipment(customer_id: CustomerId, order_id: OrderId) -> ShipmentOut:
        """Carrier, status and time of the last tracking event for one of the customer's orders."""
        with _logged("get_shipment"):
            async with sessionmaker() as session:
                params = GetShipmentInput(customer_id=customer_id, order_id=order_id)
                return await repository.get_shipment(session, params)

    @server.tool(annotations=READ_ONLY)
    async def search_kb(customer_id: CustomerId, query: KbQuery, k: KbTopK = 5) -> KbSearchOut:
        """Search help articles and past resolutions. Returns the best matches first."""
        with _logged("search_kb"):
            async with sessionmaker() as session:
                params = SearchKbInput(customer_id=customer_id, query=query, k=k)
                await repository.require_customer(session, params.customer_id)
                results = await kb_searcher.search(session, params.query, params.k)
                return KbSearchOut(results=results)

    @server.tool(annotations=WRITE)
    async def issue_refund(
        customer_id: CustomerId,
        run_id: uuid.UUID,
        idempotency_key: IdempotencyKey,
        payment_id: uuid.UUID,
        amount_paise: AmountPaise,
        reason: Reason,
        dry_run: bool,
    ) -> RefundResultOut:
        """Refund part or all of one of the customer's payments. Money is in paise.

        Call with dry_run=true first; dry_run=false with the same idempotency_key then executes
        it. A key seen before returns the stored outcome and never refunds twice.
        """
        with _logged("issue_refund"):
            async with write_sessionmaker() as session:
                params = IssueRefundInput(
                    customer_id=customer_id,
                    run_id=run_id,
                    idempotency_key=idempotency_key,
                    payment_id=payment_id,
                    amount_paise=amount_paise,
                    reason=reason,
                    dry_run=dry_run,
                )
                return await actions.run_action(
                    session, REFUND, params, now=clock(), auto_cap_paise=auto_refund_cap_paise
                )

    @server.tool(annotations=WRITE)
    async def reship_order(
        customer_id: CustomerId,
        run_id: uuid.UUID,
        idempotency_key: IdempotencyKey,
        order_id: OrderId,
        reason: Reason,
        dry_run: bool,
    ) -> ReshipResultOut:
        """Send the items of a lost or delayed order again, once, at no cost to the customer.

        Call with dry_run=true first; dry_run=false with the same idempotency_key then executes
        it. Refused for any other shipment status and for an order that has a refund.
        """
        with _logged("reship_order"):
            async with write_sessionmaker() as session:
                params = ReshipOrderInput(
                    customer_id=customer_id,
                    run_id=run_id,
                    idempotency_key=idempotency_key,
                    order_id=order_id,
                    reason=reason,
                    dry_run=dry_run,
                )
                return await actions.run_action(
                    session, RESHIP, params, now=clock(), auto_cap_paise=auto_refund_cap_paise
                )

    @server.tool(annotations=WRITE)
    async def record_risk(
        customer_id: CustomerId,
        run_id: uuid.UUID,
        idempotency_key: IdempotencyKey,
        risk_score: Annotated[int, Field(ge=0, le=100)],
        risk_breakdown: RiskBreakdownIn,
        route: RiskRoute,
        refunds_and_reships_last_30_days: Annotated[int, Field(ge=0)],
    ) -> RecordRiskOut:
        """Store the risk score and route of a proposed action (after its dry run).

        approval holds it as pending_approval, blocked as blocked; only auto, with a score
        below the approval threshold and for a confirmed duplicate charge or a lost shipment of a
        customer without another open or recent order, lets the write tool execute it with
        dry_run=false.
        refunds_and_reships_last_30_days is the count the score used; execution refuses if it grew.
        """
        with _logged("record_risk"):
            async with write_sessionmaker() as session:
                params = actions.RecordRiskInput(
                    customer_id=customer_id,
                    run_id=run_id,
                    idempotency_key=idempotency_key,
                    risk_score=risk_score,
                    risk_breakdown=risk_breakdown,
                    route=route,
                    refunds_and_reships_last_30_days=refunds_and_reships_last_30_days,
                )
                return await actions.record_risk(
                    session, params, now=clock(), auto_cap_paise=auto_refund_cap_paise
                )

    @server.tool(annotations=WRITE)
    async def execute_approved_action(idempotency_key: IdempotencyKey) -> ActionResultOut:
        """Execute an action that a person approved, once.

        The decision and any edit come from the approvals table. The action's rules and the risk
        score are checked again on current data; a score above the block threshold refuses.
        """
        with _logged("execute_approved_action"):
            async with write_sessionmaker() as session:
                return await actions.execute_approved_action(
                    session, idempotency_key, now=clock(), auto_cap_paise=auto_refund_cap_paise
                )

    @server.tool(annotations=WRITE)
    async def undo_action(
        idempotency_key: IdempotencyKey, requested_by: RequestedBy
    ) -> UndoResultOut:
        """Reverse an executed action, once. Refused when it can no longer be reversed safely."""
        with _logged("undo_action"):
            async with write_sessionmaker() as session:
                params = UndoInput(idempotency_key=idempotency_key, requested_by=requested_by)
                return await actions.undo_action(session, params, now=clock())

    return server


def build_app(server: MCPServer, token: str, allowed_hosts: list[str]) -> ASGIApp:
    """The HTTP app: bearer auth first, then the SDK's Host/Origin checks and MCP transport."""
    mcp_app = server.streamable_http_app(
        transport_security=TransportSecuritySettings(
            enable_dns_rebinding_protection=True, allowed_hosts=allowed_hosts
        )
    )
    return BearerAuthMiddleware(mcp_app, token)


def main() -> None:
    settings = get_settings()
    try:
        token = require_auth_token(settings)
    except AuthConfigError as exc:
        raise SystemExit(str(exc)) from None
    logging.basicConfig(level=settings.log_level, format="%(message)s")
    timeout_ms = settings.mcp_statement_timeout_ms
    read_engine = create_read_only_engine(settings.database_url, timeout_ms)
    write_engine = create_write_engine(settings.database_url, timeout_ms)
    server = build_server(
        async_sessionmaker(read_engine),
        FullTextKbSearcher(),
        write_sessionmaker=async_sessionmaker(write_engine),
        clock=lambda: clock_now(settings),
        auto_refund_cap_paise=settings.agent_auto_refund_cap_paise,
    )
    app = build_app(server, token, settings.mcp_allowed_hosts)
    # Uvicorn's access log has method, path and status only, never request headers.
    uvicorn.run(
        app, host=settings.mcp_host, port=settings.mcp_port, log_level=settings.log_level.lower()
    )


if __name__ == "__main__":
    main()
