"""The server's database connection must refuse writes, whatever the tool code does."""

import pytest
from sqlalchemy import select, text, update
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker

from app.models.business import Customer
from ticketpilot_mcp.kb_search import FullTextKbSearcher

pytestmark = pytest.mark.anyio


async def test_read_only_engine_rejects_writes(read_only_engine: AsyncEngine) -> None:
    async with async_sessionmaker(read_only_engine)() as session:
        with pytest.raises(DBAPIError, match="read-only transaction"):
            await session.execute(update(Customer).values(plan="pro"))
            await session.commit()


async def test_read_only_engine_can_read(read_only_engine: AsyncEngine) -> None:
    async with async_sessionmaker(read_only_engine)() as session:
        count = (await session.execute(select(text("count(*)")).select_from(Customer))).scalar()

    assert count == 200


async def test_full_text_search_works_while_embeddings_are_null(
    read_only_engine: AsyncEngine,
) -> None:
    async with async_sessionmaker(read_only_engine)() as session:
        null_embeddings = (
            await session.execute(text("SELECT count(*) FROM kb_chunks WHERE embedding IS NULL"))
        ).scalar()
        results = await FullTextKbSearcher().search(session, "reset my password", 3)

    assert null_embeddings == 40
    assert results
    assert results[0].source == "help/reset-password"
