"""The TicketPilot MCP server: 5 read-only tools over the fake business backend.

Run it with `ticketpilot-mcp` (streamable HTTP on MCP_HOST:MCP_PORT, path /mcp). Every
request needs `Authorization: Bearer <MCP_AUTH_TOKEN>`.

Every tool is scoped to the customer_id it is given. The server cannot know who owns the
ticket, so the agent graph must fill customer_id from the ticket, never from LLM output.
"""

import json
import logging
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime

import uvicorn
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from mcp_types import ToolAnnotations
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from starlette.types import ASGIApp

from app.core.config import get_settings
from ticketpilot_mcp import repository
from ticketpilot_mcp.auth import AuthConfigError, BearerAuthMiddleware, require_auth_token
from ticketpilot_mcp.clock import now as clock_now
from ticketpilot_mcp.db import create_read_only_engine
from ticketpilot_mcp.kb_search import FullTextKbSearcher, KbSearcher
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
    clock: Callable[[], datetime],
) -> MCPServer:
    """clock gives "now" for time-window fields; main() passes the clock module's now()."""
    server: MCPServer = MCPServer(
        "ticketpilot",
        instructions="Read-only customer data and help articles for one ticket's customer.",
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
        """The customer's most recent orders, newest first, with items. Money is in paise."""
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
    engine = create_read_only_engine(settings.database_url, settings.mcp_statement_timeout_ms)
    server = build_server(
        async_sessionmaker(engine), FullTextKbSearcher(), clock=lambda: clock_now(settings)
    )
    app = build_app(server, token, settings.mcp_allowed_hosts)
    # Uvicorn's access log has method, path and status only, never request headers.
    uvicorn.run(
        app, host=settings.mcp_host, port=settings.mcp_port, log_level=settings.log_level.lower()
    )


if __name__ == "__main__":
    main()
