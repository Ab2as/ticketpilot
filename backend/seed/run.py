"""Seed the local database with fake demo data: python -m seed.run

Safe to run more than once: each run clears the seeded tables and inserts the same data
again, in one transaction. Refuses to run when ENV=prod.
"""

import asyncio
import json
import logging
from typing import Any

from sqlalchemy import insert, text
from sqlalchemy.ext.asyncio import create_async_engine

from app import models  # noqa: F401  # registers all tables on Base.metadata
from app.core.config import get_settings
from app.core.db import Base
from seed.data import DEMO_CUSTOMERS, SeedDataset, build_dataset

logger = logging.getLogger("seed")

# Insert order follows the foreign keys.
SEEDED_TABLES: tuple[str, ...] = (
    "customers",
    "orders",
    "payments",
    "shipments",
    "tickets",
    "kb_chunks",
)
# A demo session without its customers is useless.
CLEARED_TABLES = (*SEEDED_TABLES, "demo_sessions")


def _rows_by_table(data: SeedDataset) -> dict[str, list[dict[str, Any]]]:
    return {table: getattr(data, table) for table in SEEDED_TABLES}


async def seed_database(database_url: str, *, env: str) -> dict[str, int]:
    """Clear the seeded tables and insert the seed dataset. Returns row counts per table."""
    if env == "prod":
        raise RuntimeError("Refusing to seed: ENV is prod and seeding clears tables.")

    rows_by_table = _rows_by_table(build_dataset())
    engine = create_async_engine(database_url)
    try:
        async with engine.begin() as conn:
            # CASCADE also clears agent_runs, actions and approvals, which point at tickets.
            # Table names are the fixed constants above, never user input.
            await conn.execute(text(f"TRUNCATE {', '.join(CLEARED_TABLES)} CASCADE"))
            for table, rows in rows_by_table.items():
                await conn.execute(insert(Base.metadata.tables[table]), rows)
    finally:
        await engine.dispose()
    return {table: len(rows) for table, rows in rows_by_table.items()}


def _log(event: str, **fields: Any) -> None:
    logger.info(json.dumps({"event": event, **fields}, default=str))


def main() -> None:
    settings = get_settings()
    logging.basicConfig(level=settings.log_level, format="%(message)s")
    counts = asyncio.run(seed_database(settings.database_url, env=settings.env))
    _log("seed_complete", counts=counts)
    for demo in DEMO_CUSTOMERS:
        # Fake demo accounts, printed on purpose so they can be used in the demo.
        _log(
            "demo_customer",
            key=demo.key,
            email=demo.email,
            customer_id=demo.id,
            plan=demo.plan.value,
            scenario=demo.scenario,
        )


if __name__ == "__main__":
    main()
