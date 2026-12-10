"""Database access for the MCP server. Every connection is read-only at the Postgres level."""

from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine


def create_read_only_engine(database_url: str, statement_timeout_ms: int = 5000) -> AsyncEngine:
    """Engine whose transactions Postgres runs as READ ONLY: any write fails in the database.

    This guards against a tool bug, not a hostile caller; a dedicated read-only role is the
    stronger follow-up.
    """
    return create_async_engine(
        database_url,
        pool_pre_ping=True,
        connect_args={
            "server_settings": {
                "default_transaction_read_only": "on",
                "statement_timeout": str(statement_timeout_ms),
            }
        },
    )
