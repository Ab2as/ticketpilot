"""Database access for the MCP server: one restricted engine for reads, one for writes.

Each engine switches to a NOLOGIN role at connect time (created in migration 0004,
extended in 0006), so Postgres itself limits what tool code can touch:
- the read engine runs as tp_mcp_reader (SELECT on the read tools' tables) in READ ONLY
  transactions;
- the write engine runs as tp_mcp_writer (refund columns of payments, rows in
  actions; reads the decision in approvals and a customer's plan and lifetime value) and is
  given only to ticketpilot_mcp/actions.py.

This guards against a tool bug, not a stolen login: the login can still RESET ROLE. Separate
LOGIN roles with their own passwords are the stronger follow-up.
"""

from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

READ_ROLE = "tp_mcp_reader"
WRITE_ROLE = "tp_mcp_writer"


def _engine(database_url: str, server_settings: dict[str, str]) -> AsyncEngine:
    return create_async_engine(
        database_url, pool_pre_ping=True, connect_args={"server_settings": server_settings}
    )


def create_read_only_engine(database_url: str, statement_timeout_ms: int = 5000) -> AsyncEngine:
    """Engine whose transactions Postgres runs as READ ONLY, as the reader role."""
    return _engine(
        database_url,
        {
            "role": READ_ROLE,
            "default_transaction_read_only": "on",
            "statement_timeout": str(statement_timeout_ms),
        },
    )


def create_write_engine(database_url: str, statement_timeout_ms: int = 5000) -> AsyncEngine:
    """Engine for the write tools only, as the writer role."""
    return _engine(
        database_url, {"role": WRITE_ROLE, "statement_timeout": str(statement_timeout_ms)}
    )
