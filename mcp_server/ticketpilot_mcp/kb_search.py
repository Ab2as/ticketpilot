"""Knowledge-base retrieval behind one interface, so full-text search can be swapped for vectors."""

import re
from typing import Protocol

from sqlalchemy import cast, func, select
from sqlalchemy.dialects.postgresql import REGCONFIG
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.kb import KbChunk
from ticketpilot_mcp.schemas import KbResult

_WORD = re.compile(r"\w+")
_TS_CONFIG = cast("english", REGCONFIG)


class KbSearcher(Protocol):
    async def search(self, session: AsyncSession, query: str, k: int) -> list[KbResult]:
        """Return up to k chunks most relevant to query, best first."""
        ...


class FullTextKbSearcher:
    """Postgres full-text search over kb_chunks.text. Ignores the embedding column entirely.

    Words are OR-ed so a long, natural-language question still matches; ts_rank puts the
    chunks that match more of the words first.
    """

    async def search(self, session: AsyncSession, query: str, k: int) -> list[KbResult]:
        words = _WORD.findall(query)
        if not words:
            return []
        # Each term is only \w characters, so it cannot carry tsquery operators.
        ts_query = func.to_tsquery(_TS_CONFIG, " | ".join(words))
        document = func.to_tsvector(_TS_CONFIG, KbChunk.text)
        rank = func.ts_rank(document, ts_query).label("score")
        stmt = (
            select(KbChunk.id, KbChunk.source, KbChunk.text, rank)
            .where(document.op("@@")(ts_query))
            .order_by(rank.desc(), KbChunk.id)
            .limit(k)
        )
        rows = (await session.execute(stmt)).all()
        return [
            KbResult(id=row.id, source=row.source, text=row.text, score=float(row.score))
            for row in rows
        ]
