"""python -m app.demo.cleanup: expired visitors go completely, nothing else is touched."""

import asyncio
import logging
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.api.tickets import get_agent_runner
from app.core.config import Settings, get_settings
from app.core.db import get_session
from app.demo import cleanup
from app.demo.access import Visitor, lock_own_customer
from app.demo.sessions import SESSION_COOKIE, NewDemo, start_demo
from app.main import app
from app.models.demo import DemoSession, DemoUsage
from app.models.support import Action, Approval, Ticket
from tests.agents.fakes import FakeLLM
from tests.api.conftest import ORIGIN, add_action, add_ticket, make_runner
from tests.limits import NO_LIMITS

Sessions = async_sessionmaker[AsyncSession]
SETTINGS = Settings(
    database_url="postgresql+asyncpg://unused/unused",
    env="test",
    allowed_origins=[ORIGIN],
    **NO_LIMITS,  # type: ignore[arg-type]
)
TABLES = (
    "demo_sessions", "customers", "orders", "payments", "shipments", "tickets", "agent_runs",
    "actions", "approvals", "kb_chunks", "eval_cases", "eval_runs",
)  # fmt: skip


@pytest.fixture
async def sessions(seeded_url: str) -> AsyncIterator[Sessions]:
    engine = create_async_engine(seeded_url)
    yield async_sessionmaker(engine, expire_on_commit=False)
    await engine.dispose()


async def _snapshot(sessions: Sessions) -> dict[str, list[str]]:
    async with sessions() as session:
        return {
            table: sorted((await session.scalars(text(f"SELECT t::text FROM {table} t"))).all())  # noqa: S608
            for table in TABLES
        }


async def _visitor(sessions: Sessions, *, expired: bool = False) -> NewDemo:
    async with sessions() as session:
        demo = await start_demo(session, old_token=None, ip="192.0.2.1", settings=SETTINGS)
        if expired:
            await session.execute(
                update(DemoSession)
                .where(DemoSession.id == demo.session_id)
                .values(expires_at=datetime.now(UTC) - timedelta(minutes=1))
            )
            await session.commit()
    return demo


def _customer(demo: NewDemo) -> uuid.UUID:
    return demo.customers[0].id


async def _work(sessions: Sessions, customer_id: uuid.UUID) -> None:
    """A ticket, an approved action, an undone one with the audit row of its undo."""
    await add_ticket(sessions, customer_id)
    _, approved = await add_action(sessions, customer_id, "executed")
    _, undone = await add_action(sessions, customer_id, "undone")
    async with sessions() as session:
        run_id = (await session.get_one(Action, undone)).run_id
        session.add(
            Action(
                run_id=run_id,
                tool="undo_refund",
                idempotency_key=f"undo-{undone}",
                params={},
                status="executed",
            )
        )
        for action_id in (approved, undone):
            session.add(
                Approval(
                    action_id=action_id,
                    reviewer="demo visitor",
                    decision="approved",
                    decided_at=datetime.now(UTC),
                )
            )
        await session.commit()


async def _cleanup(sessions: Sessions, now: datetime | None = None) -> cleanup.CleanupResult:
    return await cleanup.delete_expired_visitors(sessions, now=now or datetime.now(UTC))


async def test_removes_everything_of_expired_visitors_and_nothing_else(sessions: Sessions) -> None:
    active = await _visitor(sessions)
    await _work(sessions, _customer(active))
    async with sessions() as session:  # someone who is not a visitor, with an audit trail too
        seeded = (
            await session.execute(
                text("SELECT id FROM customers WHERE demo_session_id IS NULL LIMIT 1")
            )
        ).scalar_one()
    await _work(sessions, seeded)
    before = await _snapshot(sessions)
    assert all(before[t] for t in TABLES if not t.startswith("eval"))
    for _ in range(2):
        await _work(sessions, _customer(await _visitor(sessions, expired=True)))

    result = await _cleanup(sessions)

    assert result == cleanup.CleanupResult(deleted=2, skipped=0, failed=0)
    assert await _snapshot(sessions) == before
    assert await _cleanup(sessions) == cleanup.CleanupResult(deleted=0, skipped=0, failed=0)


async def test_a_restarted_demo_is_removed_at_once(sessions: Sessions) -> None:
    old = await _visitor(sessions)
    async with sessions() as session:
        new = await start_demo(session, old_token=old.token, ip="192.0.2.1", settings=SETTINGS)

    assert (await _cleanup(sessions)).deleted == 1

    async with sessions() as session:
        assert await session.get(DemoSession, old.session_id) is None
        assert await session.get(DemoSession, new.session_id) is not None


@pytest.mark.parametrize(("age", "deleted"), [(timedelta(minutes=59), 0), (timedelta(hours=2), 1)])
async def test_a_visitor_with_a_running_agent_waits_until_the_run_is_stale(
    sessions: Sessions, age: timedelta, deleted: int
) -> None:
    demo = await _visitor(sessions, expired=True)
    await add_action(
        sessions,
        _customer(demo),
        "proposed",
        graph_state={"outcome": None},
        created_at=datetime.now(UTC) - age,
    )
    before = await _snapshot(sessions)

    result = await _cleanup(sessions)

    assert (result.deleted, result.skipped) == (deleted, 1 - deleted)
    assert (await _snapshot(sessions) == before) is (deleted == 0)


def _fail_for(bad: uuid.UUID, monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
    real = cleanup.delete_visitor

    async def delete(session: AsyncSession, session_id: uuid.UUID, *, now: datetime) -> bool:
        deleted = await real(session, session_id, now=now)
        if session_id == bad:
            raise error
        return deleted

    monkeypatch.setattr(cleanup, "delete_visitor", delete)


async def test_one_failure_does_not_stop_the_others(
    sessions: Sessions, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    demos = [await _visitor(sessions, expired=True) for _ in range(3)]
    bad = demos[1]
    _fail_for(bad.session_id, monkeypatch, RuntimeError("private database text"))

    with caplog.at_level(logging.INFO, logger="ticketpilot.demo"):
        result = await _cleanup(sessions)

    assert result == cleanup.CleanupResult(deleted=2, skipped=0, failed=1)
    assert str(bad.session_id) in caplog.text and "RuntimeError" in caplog.text
    assert "private database text" not in caplog.text
    async with sessions() as session:
        left = await session.scalar(
            text("SELECT count(*) FROM customers WHERE demo_session_id = :s"),
            {"s": bad.session_id},
        )
    assert left == 8  # rolled back as a whole, not half-deleted


@pytest.mark.parametrize("fails", [False, True])
def test_exit_code_says_whether_a_visitor_failed(
    seeded_url: str, monkeypatch: pytest.MonkeyPatch, fails: bool
) -> None:
    async def prepare() -> None:
        engine = create_async_engine(seeded_url)
        demo = await _visitor(async_sessionmaker(engine, expire_on_commit=False), expired=True)
        await engine.dispose()
        if fails:
            _fail_for(demo.session_id, monkeypatch, RuntimeError())

    asyncio.run(prepare())
    assert asyncio.run(cleanup.run(seeded_url)) == (1 if fails else 0)


# --- a ticket created while its visitor is deleted -------------------------------------------


async def _until_blocked(sessions: Sessions) -> None:
    """Until one connection of this database waits for a lock of another."""
    async with asyncio.timeout(5):
        while True:
            async with sessions() as session:
                waiting = await session.scalar(
                    text(
                        "SELECT count(*) FROM pg_stat_activity "
                        "WHERE datname = current_database() AND wait_event_type = 'Lock'"
                    )
                )
            if waiting:
                return
            await asyncio.sleep(0.02)


async def _rows_of(sessions: Sessions, demo: NewDemo) -> dict[str, int]:
    ids = [c.id for c in demo.customers]
    async with sessions() as session:

        async def count(sql: str, **params: Any) -> int:
            return int(await session.scalar(text(sql), params) or 0)

        return {
            "sessions": await count(
                "SELECT count(*) FROM demo_sessions WHERE id = :s", s=demo.session_id
            ),
            "customers": await count("SELECT count(*) FROM customers WHERE id = ANY(:i)", i=ids),
            "orders": await count("SELECT count(*) FROM orders WHERE customer_id = ANY(:i)", i=ids),
            "tickets": await count(
                "SELECT count(*) FROM tickets WHERE customer_id = ANY(:i)", i=ids
            ),
        }


GONE = {"sessions": 0, "customers": 0, "orders": 0, "tickets": 0}
Post = Callable[[NewDemo], Awaitable[int]]


@pytest.fixture
async def post_ticket(sessions: Sessions) -> AsyncIterator[Post]:
    async def session_override() -> AsyncIterator[AsyncSession]:
        async with sessions() as session:
            yield session

    app.dependency_overrides[get_session] = session_override
    app.dependency_overrides[get_agent_runner] = lambda: make_runner(sessions, FakeLLM([]))
    app.dependency_overrides[get_settings] = lambda: SETTINGS

    async def post(demo: NewDemo) -> int:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="https://test",
            cookies={SESSION_COOKIE: demo.token},
            headers={"Origin": ORIGIN},
        ) as client:
            body = {"customer_id": str(_customer(demo)), "subject": "s", "body": "b"}
            return (await client.post("/tickets", json=body)).status_code

    yield post
    app.dependency_overrides.clear()


async def test_a_ticket_sent_while_its_visitor_is_being_deleted_is_refused(
    sessions: Sessions, post_ticket: Post
) -> None:
    demo = await _visitor(sessions)  # still valid when the request checks it
    tomorrow = datetime.now(UTC) + timedelta(hours=25)
    async with sessions() as deleting:
        assert await cleanup.delete_visitor(deleting, demo.session_id, now=tomorrow)
        request = asyncio.create_task(post_ticket(demo))
        await _until_blocked(sessions)
        await deleting.commit()

    assert await request == 404
    assert await _rows_of(sessions, demo) == GONE


async def test_a_ticket_not_yet_committed_is_removed_with_its_visitor(sessions: Sessions) -> None:
    demo = await _visitor(sessions)
    tomorrow = datetime.now(UTC) + timedelta(hours=25)
    async with sessions() as creating:
        # The steps of POST /tickets, stopped just before its commit.
        customer_id = await lock_own_customer(creating, Visitor(demo.session_id), _customer(demo))
        assert customer_id is not None
        creating.add(Ticket(customer_id=customer_id, subject="s", body="b", status="open"))
        await creating.flush()
        deleting = asyncio.create_task(_cleanup(sessions, now=tomorrow))
        await _until_blocked(sessions)
        await creating.commit()

    assert (await deleting).deleted == 1
    assert await _rows_of(sessions, demo) == GONE


async def test_an_agent_that_starts_after_the_deletion_leaves_nothing(sessions: Sessions) -> None:
    demo = await _visitor(sessions, expired=True)
    ticket_id = await add_ticket(sessions, _customer(demo))
    assert (await _cleanup(sessions)).deleted == 1

    await make_runner(sessions, FakeLLM([])).run(ticket_id)

    async with sessions() as session:
        assert await session.scalar(text("SELECT count(*) FROM agent_runs")) == 0


# --- hourly, and in more than one copy -------------------------------------------------------


async def test_copies_at_once_delete_each_visitor_once(sessions: Sessions) -> None:
    for _ in range(5):
        await _work(sessions, _customer(await _visitor(sessions, expired=True)))
    active = await _visitor(sessions)

    results = await asyncio.gather(*(cleanup.clean_up(sessions) for _ in range(3)))

    assert sum(result.deleted for result in results) == 5
    assert sum(result.failed for result in results) == 0
    async with sessions() as session:
        assert (await session.scalars(text("SELECT id FROM demo_sessions"))).all() == [
            active.session_id
        ]


async def test_usage_is_kept_for_a_day_and_outlives_the_visitor(sessions: Sessions) -> None:
    """Deleting it earlier would reset a limit."""
    now = datetime.now(UTC)
    ages = {"old": timedelta(hours=24, minutes=1), "new": timedelta(hours=23, minutes=59)}
    async with sessions() as session:
        for ip, age in ages.items():
            for slot in (None, now):  # a slot that is still open belongs to the recovery
                session.add(
                    DemoUsage(
                        kind="ticket",
                        visitor_id=uuid.uuid4(),
                        ip=ip,
                        ticket_id=uuid.uuid4(),
                        created_at=now - age,
                        slot_expires_at=slot,
                    )
                )
        await session.commit()
    await _visitor(sessions, expired=True)

    await asyncio.gather(*(cleanup.clean_up(sessions) for _ in range(2)))

    async with sessions() as session:
        left = (await session.scalars(text("SELECT ip FROM demo_usage ORDER BY ip"))).all()
    assert left == ["192.0.2.1", "new", "new", "old"]
