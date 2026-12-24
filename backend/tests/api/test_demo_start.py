"""POST /demo/start: the session cookie and the visitor's own copy of the demo data."""

import hashlib
import uuid
from collections import Counter
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import select, text, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings, get_settings
from app.main import app
from app.models.business import Customer, Order, Payment, Shipment
from app.models.demo import DemoSession
from seed.data import DEMO_CUSTOMERS
from tests.api.conftest import DemoClient, NewVisitor

Sessions = async_sessionmaker[AsyncSession]


async def _session_of(sessionmaker: Sessions, client: DemoClient) -> DemoSession:
    async with sessionmaker() as session:
        return (
            await session.scalars(
                select(DemoSession)
                .join(Customer, Customer.demo_session_id == DemoSession.id)
                .where(Customer.id == client.customers["duplicate_charge"])
            )
        ).one()


@pytest.mark.parametrize(("env", "secure"), [("local", False), ("demo", True), ("prod", True)])
async def test_cookie_flags(api: NewVisitor, env: Any, secure: bool) -> None:
    client = await api()
    app.dependency_overrides[get_settings] = lambda: Settings(
        database_url="postgresql+asyncpg://unused/unused", env=env, reference_now=None
    )

    response = await client.start_demo()

    [cookie] = response.headers.get_list("set-cookie")
    flags = {part.strip().lower() for part in cookie.split(";")[1:]}
    assert {"httponly", "samesite=lax", "path=/", "max-age=86400"} <= flags
    assert ("secure" in flags) is secure


async def test_only_a_hash_of_the_token_is_stored(api: NewVisitor, sessionmaker: Sessions) -> None:
    client = await api()
    token = client.cookies["demo_session"]
    stored = await _session_of(sessionmaker, client)

    assert len(token) >= 43  # 256 random bits
    assert stored.token_hash == hashlib.sha256(token.encode()).hexdigest()
    left = stored.expires_at - datetime.now(UTC)
    assert timedelta(hours=23, minutes=59) < left <= timedelta(hours=24)
    async with sessionmaker() as session:
        rows = (await session.execute(text("SELECT s::text FROM demo_sessions s"))).scalars()
        assert not any(token in row for row in rows)


async def test_the_token_is_only_in_the_cookie(api: NewVisitor) -> None:
    client = await api()

    response = await client.start_demo()

    assert client.cookies["demo_session"] not in response.text


async def _shape(sessionmaker: Sessions, ids: list[uuid.UUID]) -> Counter[tuple[Any, ...]]:
    """What the scenarios depend on, without the values that must differ per copy."""
    async with sessionmaker() as session:
        rows = await session.execute(
            select(
                Customer.name, Customer.plan, Customer.lifetime_value_paise, Order.status,
                Order.amount_paise, Order.created_at, Payment.status, Payment.amount_paise,
                Payment.refunded_amount_paise, Payment.refunded_at, Shipment.status,
            )
            .join(Order, Order.customer_id == Customer.id)
            .join(Payment, Payment.order_id == Order.id)
            .outerjoin(Shipment, Shipment.order_id == Order.id)
            .where(Customer.id.in_(ids))
        )  # fmt: skip
        return Counter(tuple(row) for row in rows)


async def test_a_visitor_gets_all_eight_scenarios_with_the_same_facts(
    api: NewVisitor, sessionmaker: Sessions
) -> None:
    client = await api()

    assert list(client.customers) == [d.key for d in DEMO_CUSTOMERS]
    copied = await _shape(sessionmaker, list(client.customers.values()))
    seeded = await _shape(sessionmaker, [d.id for d in DEMO_CUSTOMERS])
    assert copied == seeded
    assert sum(copied.values()) == 14


async def test_copies_share_no_id_email_or_payment_reference(
    api: NewVisitor, sessionmaker: Sessions
) -> None:
    """Between two visitors, and between a visitor and the seeded rows."""
    first, second = await api(), await api()
    demo_ids = {d.id for d in DEMO_CUSTOMERS}
    assert not demo_ids & {*first.customers.values(), *second.customers.values()}
    assert not set(first.customers.values()) & set(second.customers.values())
    async with sessionmaker() as session:
        for client in (first, second):
            ids = list(client.customers.values())
            emails = set(await session.scalars(select(Customer.email).where(Customer.id.in_(ids))))
            assert len(emails) == 8
            assert all(e.startswith("demo") and e.endswith("@example.com") for e in emails)
        refs = list(await session.scalars(select(Payment.gateway_ref)))
    assert len(refs) == len(set(refs))


async def test_starting_again_gives_a_fresh_copy_and_ends_the_old_session(
    api: NewVisitor, sessionmaker: Sessions
) -> None:
    client = await api()
    old_customers, old_token = client.customers, client.cookies["demo_session"]
    old = await _session_of(sessionmaker, client)
    before = datetime.now(UTC)

    await client.start_demo()

    assert not set(old_customers.values()) & set(client.customers.values())
    async with sessionmaker() as session:
        ended = await session.get_one(DemoSession, old.id)
    assert before <= ended.expires_at <= datetime.now(UTC)  # so cleanup removes its data
    client.cookies.clear()
    client.cookies.set("demo_session", old_token)
    assert (await client.get("/tickets")).status_code == 401


async def test_starting_again_does_not_move_an_expiry_that_has_passed(
    api: NewVisitor, sessionmaker: Sessions
) -> None:
    client = await api()
    old = await _session_of(sessionmaker, client)
    long_ago = datetime.now(UTC) - timedelta(days=2)
    async with sessionmaker() as session:
        await session.execute(
            update(DemoSession).where(DemoSession.id == old.id).values(expires_at=long_ago)
        )
        await session.commit()

    await client.start_demo()

    async with sessionmaker() as session:
        assert (await session.get_one(DemoSession, old.id)).expires_at == long_ago
