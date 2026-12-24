"""Visitor sessions of the public demo: a random token in a cookie, its hash in the database."""

import hashlib
import secrets
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

from sqlalchemy import insert, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.business import Customer, Order, Payment, Shipment
from app.models.demo import DemoSession
from seed.data import DEMO_CUSTOMERS
from seed.demo import demo_copy

SESSION_COOKIE = "demo_session"
SESSION_LIFETIME = timedelta(hours=24)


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


async def start_demo(session: AsyncSession, *, old_token: str | None) -> NewDemo:
    """A new visitor with a fresh copy of the demo data. Ends the session of old_token."""
    now = datetime.now(UTC)
    if old_token is not None:
        # Expired, not deleted: cleanup removes the data in its own time.
        await session.execute(
            update(DemoSession)
            .where(DemoSession.token_hash == _hash(old_token), DemoSession.expires_at > now)
            .values(expires_at=now)
        )
    token = secrets.token_urlsafe(32)
    session_id = uuid.uuid4()
    copy = demo_copy(session_id)
    await session.execute(
        insert(DemoSession).values(
            id=session_id, token_hash=_hash(token), expires_at=now + SESSION_LIFETIME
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
