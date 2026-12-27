"""Visitor sessions of the public demo: a random token in a cookie, its hash in the database."""

import hashlib
import secrets
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

from sqlalchemy import insert, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.demo.limits import reserve_start
from app.models.business import Customer, Order, Payment, Shipment
from app.models.demo import DemoSession
from seed.data import DEMO_CUSTOMERS
from seed.demo import demo_copy

SESSION_COOKIE = "demo_session"


@dataclass(frozen=True)
class NewCustomer:
    id: uuid.UUID
    key: str
    name: str
    scenario: str


@dataclass(frozen=True)
class NewDemo:
    session_id: uuid.UUID
    # For the cookie only: never log or store it.
    token: str = field(repr=False)
    customers: list[NewCustomer]


def _hash(token: str) -> str:
    # The token is 256 random bits, so a fast hash without a salt cannot be guessed back.
    return hashlib.sha256(token.encode()).hexdigest()


async def start_demo(
    session: AsyncSession, *, old_token: str | None, ip: str, settings: Settings
) -> NewDemo:
    """A fresh copy of the demo data, or LimitExceededError.

    The owner of old_token stays the same visitor, for the limits, also when it has expired. Their
    earlier sessions end.
    """
    visitor_id = None
    if old_token is not None:
        visitor_id = await session.scalar(
            select(DemoSession.visitor_id).where(DemoSession.token_hash == _hash(old_token))
        )
    visitor_id = visitor_id or uuid.uuid4()
    await reserve_start(session, settings, visitor_id=visitor_id, ip=ip)
    token = secrets.token_urlsafe(32)
    session_id = uuid.uuid4()
    copy = demo_copy(session_id)
    await session.execute(
        insert(DemoSession).values(
            id=session_id,
            token_hash=_hash(token),
            expires_at=datetime.now(UTC) + timedelta(hours=settings.demo_session_hours),
            visitor_id=visitor_id,
        )
    )
    await session.execute(insert(Customer), copy.customers)
    await session.execute(insert(Order), copy.orders)
    await session.execute(insert(Payment), copy.payments)
    await session.execute(insert(Shipment), copy.shipments)
    await session.commit()
    return NewDemo(
        session_id=session_id,
        token=token,
        customers=[
            NewCustomer(id=row["id"], key=demo.key, name=demo.name, scenario=demo.scenario)
            for row, demo in zip(copy.customers, DEMO_CUSTOMERS, strict=True)
        ],
    )


async def find_session(session: AsyncSession, token: str) -> uuid.UUID | None:
    """The id of the token's session, unless it has expired."""
    found: uuid.UUID | None = await session.scalar(
        select(DemoSession.id).where(
            DemoSession.token_hash == _hash(token), DemoSession.expires_at > datetime.now(UTC)
        )
    )
    return found
