"""The per-customer lock, shared by the MCP server's write tools and the demo cleanup."""

import uuid

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession


async def lock_customer(session: AsyncSession, customer_id: uuid.UUID) -> None:
    """Serialize actions and undos per customer. Every path that changes something calls this.

    Transaction-scoped advisory lock, held until the caller commits or rolls back, so one
    change and its audit row are committed before the next one counts the customer's refunds.
    LOCK ORDER, the same everywhere so that no two paths can deadlock: customer (this lock),
    then the action row, then the action's target row.
    """
    await session.execute(
        select(func.pg_advisory_xact_lock(func.hashtextextended(str(customer_id), 0)))
    )
