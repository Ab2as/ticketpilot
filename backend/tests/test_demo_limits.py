"""app/demo/limits.py: each limit on its own, simultaneous requests, and slots after a crash."""

import asyncio
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import func, select, text, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.core.config import Settings
from app.demo import limits
from app.demo.limits import LimitExceededError, LimitReason
from app.demo.sessions import NewDemo, start_demo
from app.models.demo import DemoSession, DemoUsage
from tests.limits import NO_LIMITS

Sessions = async_sessionmaker[AsyncSession]
IP = "192.0.2.1"


@pytest.fixture
async def sessions(migrated_url: str) -> AsyncIterator[Sessions]:
    engine = create_async_engine(migrated_url, pool_size=20)
    yield async_sessionmaker(engine, expire_on_commit=False)
    await engine.dispose()


def _settings(**limit: Any) -> Settings:
    """No limit is in the way except the given ones."""
    values: dict[str, Any] = {**NO_LIMITS, **limit}
    return Settings(database_url="postgresql+asyncpg://unused/unused", _env_file=None, **values)  # type: ignore[call-arg]


async def _start(
    sessions: Sessions, settings: Settings, *, ip: str = IP, old_token: str | None = None
) -> NewDemo:
    async with sessions() as session:
        return await start_demo(session, old_token=old_token, ip=ip, settings=settings)


async def _ticket(
    sessions: Sessions, settings: Settings, demo: NewDemo, *, ip: str = IP
) -> uuid.UUID:
    ticket_id = uuid.uuid4()
    async with sessions() as session:
        await limits.reserve_ticket(
            session, settings, session_id=demo.session_id, ip=ip, ticket_id=ticket_id
        )
        await session.commit()
    return ticket_id


async def _finish(sessions: Sessions, ticket_id: uuid.UUID) -> None:
    async with sessions() as session:
        await limits.release_slot(session, ticket_id)
        await session.commit()


async def _age(sessions: Sessions, by: timedelta) -> None:
    async with sessions() as session:
        await session.execute(update(DemoUsage).values(created_at=DemoUsage.created_at - by))
        await session.commit()


async def _usage(sessions: Sessions) -> int:
    async with sessions() as session:
        return int(await session.scalar(select(func.count(DemoUsage.id))) or 0)


async def _refused(call: Awaitable[Any]) -> LimitExceededError:
    with pytest.raises(LimitExceededError) as refused:
        await call
    return refused.value


def test_the_defaults() -> None:
    settings = Settings(database_url="postgresql+asyncpg://u/u", _env_file=None)  # type: ignore[call-arg]
    assert {name: getattr(settings, name) for name in NO_LIMITS} == {
        "demo_tickets_per_visitor_hour": 10,
        "demo_tickets_per_ip_hour": 20,
        "demo_tickets_per_ip_day": 40,
        "demo_tickets_per_day": 200,
        "demo_runs_per_visitor": 1,
        "demo_runs_per_ip": 1,
        "demo_runs_total": 2,
        "demo_starts_per_ip_hour": 5,
        "demo_starts_per_ip_day": 10,
        "demo_active_visitors": 200,
        "demo_streams_per_visitor": 3,
    }
    assert settings.demo_session_hours == 4


# --- tickets ---------------------------------------------------------------------------------

TICKET_WINDOWS: list[tuple[str, LimitReason, timedelta]] = [
    ("demo_tickets_per_visitor_hour", "visitor_limit", timedelta(hours=1)),
    ("demo_tickets_per_ip_hour", "ip_limit", timedelta(hours=1)),
    ("demo_tickets_per_ip_day", "ip_limit", timedelta(days=1)),
    ("demo_tickets_per_day", "daily_limit", timedelta(days=1)),
]


@pytest.mark.parametrize(("limit", "reason", "window"), TICKET_WINDOWS)
async def test_ticket_windows(
    sessions: Sessions, limit: str, reason: LimitReason, window: timedelta
) -> None:
    settings = _settings(**{limit: 2})
    demo = await _start(sessions, settings)
    await _ticket(sessions, settings, demo)
    await _age(sessions, timedelta(minutes=10))
    await _ticket(sessions, settings, demo)

    refused = await _refused(_ticket(sessions, settings, demo))

    assert refused.reason == reason
    # Until the older of the two leaves the window.
    left = window - timedelta(minutes=10)
    assert left - timedelta(seconds=30) < timedelta(seconds=refused.retry_after) <= left
    await _age(sessions, left)
    await _ticket(sessions, settings, demo)


@pytest.mark.parametrize(
    ("limit", "free_for"),
    [
        ("demo_tickets_per_visitor_hour", "other visitor"),
        ("demo_runs_per_visitor", "other visitor"),
        ("demo_tickets_per_ip_hour", "other ip"),
        ("demo_runs_per_ip", "other ip"),
        ("demo_tickets_per_ip_day", "other ip"),
        ("demo_tickets_per_day", None),
        ("demo_runs_total", None),
    ],
)
async def test_whom_a_ticket_limit_counts(
    sessions: Sessions, limit: str, free_for: str | None
) -> None:
    settings = _settings(**{limit: 1})
    first, second = await _start(sessions, settings), await _start(sessions, settings)
    await _ticket(sessions, settings, first)

    tries = {
        "other visitor": lambda: _ticket(sessions, settings, second),
        "other ip": lambda: _ticket(sessions, settings, first, ip="192.0.2.2"),
    }
    for who, attempt in tries.items():
        if who == free_for:
            await attempt()
        else:
            await _refused(attempt())


@pytest.mark.parametrize(
    ("limit", "reason"),
    [
        ("demo_runs_per_visitor", "run_in_progress"),
        ("demo_runs_per_ip", "ip_limit"),
        ("demo_runs_total", "demo_busy"),
    ],
)
async def test_a_run_holds_its_slot_until_it_is_released(
    sessions: Sessions, limit: str, reason: str
) -> None:
    settings = _settings(**{limit: 1})
    demo = await _start(sessions, settings)
    running = await _ticket(sessions, settings, demo)

    refused = await _refused(_ticket(sessions, settings, demo))

    assert refused.reason == reason and refused.retry_after > 0
    await _finish(sessions, running)
    await _ticket(sessions, settings, demo)


async def test_the_longest_wait_is_the_one_reported(sessions: Sessions) -> None:
    settings = _settings(
        demo_runs_per_visitor=1, demo_tickets_per_visitor_hour=1, demo_tickets_per_day=1
    )
    demo = await _start(sessions, settings)
    await _ticket(sessions, settings, demo)

    assert (await _refused(_ticket(sessions, settings, demo))).reason == "daily_limit"


async def test_one_person_without_a_cookie_cannot_take_every_run(sessions: Sessions) -> None:
    """With the default limits: two visitors of one IP, and then somebody else."""
    settings = Settings(database_url="postgresql+asyncpg://unused/unused", _env_file=None)  # type: ignore[call-arg]
    first, second = await _start(sessions, settings), await _start(sessions, settings)
    await _ticket(sessions, settings, first)

    refused = await _refused(_ticket(sessions, settings, second))
    assert refused.reason == "ip_limit"
    # Not "many requests": it may be the first ticket of somebody in the same office.
    assert refused.message == limits.NETWORK_RUN_MESSAGE
    # Their own ticket is the better explanation, when there is one.
    assert (await _refused(_ticket(sessions, settings, first))).reason == "run_in_progress"

    other = await _start(sessions, settings, ip="192.0.2.2")
    await _ticket(sessions, settings, other, ip="192.0.2.2")


async def test_a_refused_ticket_is_not_counted(sessions: Sessions) -> None:
    settings = _settings(demo_tickets_per_visitor_hour=1)
    demo = await _start(sessions, settings)
    await _ticket(sessions, settings, demo)
    before = await _usage(sessions)

    for _ in range(3):
        await _refused(_ticket(sessions, settings, demo))

    assert await _usage(sessions) == before


# --- restarting ------------------------------------------------------------------------------


@pytest.mark.parametrize("limit", ["demo_tickets_per_visitor_hour", "demo_runs_per_visitor"])
async def test_restarting_does_not_reset_a_visitor_limit(sessions: Sessions, limit: str) -> None:
    settings = _settings(**{limit: 1})
    demo = await _start(sessions, settings)
    await _ticket(sessions, settings, demo)

    again = await _start(sessions, settings, old_token=demo.token)
    # The cookie of a session that has already ended does not make a new visitor either.
    and_again = await _start(sessions, settings, old_token=demo.token)

    for restarted in (again, and_again):
        await _refused(_ticket(sessions, settings, restarted, ip="192.0.2.9"))


async def test_a_visitor_has_one_live_session_however_they_restart(sessions: Sessions) -> None:
    settings = _settings()
    demo = await _start(sessions, settings)
    for _ in range(3):
        await _start(sessions, settings, old_token=demo.token)

    async with sessions() as session:
        live = select(func.count(DemoSession.id)).where(DemoSession.expires_at > datetime.now(UTC))
        assert await session.scalar(live) == 1


# --- demo starts -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("limit", "window"),
    [
        ("demo_starts_per_ip_hour", timedelta(hours=1)),
        ("demo_starts_per_ip_day", timedelta(days=1)),
    ],
)
async def test_start_windows(sessions: Sessions, limit: str, window: timedelta) -> None:
    settings = _settings(**{limit: 2})
    demo = await _start(sessions, settings)
    await _start(sessions, settings)

    refused = await _refused(_start(sessions, settings, old_token=demo.token))

    assert refused.reason == "ip_limit"
    assert window - timedelta(seconds=30) < timedelta(seconds=refused.retry_after) <= window
    async with sessions() as session:  # the refused restart did not end the old session
        old = await session.get_one(DemoSession, demo.session_id)
        assert old.expires_at > datetime.now(UTC)
        assert await session.scalar(text("SELECT count(*) FROM customers")) == 16
    await _start(sessions, settings, ip="192.0.2.2")
    await _age(sessions, window)
    await _start(sessions, settings)


async def test_active_visitors(sessions: Sessions) -> None:
    settings = _settings(demo_active_visitors=2, demo_session_hours=4)
    demo = await _start(sessions, settings)
    await _start(sessions, settings)

    refused = await _refused(_start(sessions, settings, ip="192.0.2.2"))

    assert refused.reason == "demo_busy"
    assert 4 * 3600 - 30 < refused.retry_after <= 4 * 3600
    await _start(sessions, settings, old_token=demo.token)  # takes the place of their own
    async with sessions() as session:
        await session.execute(update(DemoSession).values(expires_at=datetime.now(UTC)))
        await session.commit()
    await _start(sessions, settings, ip="192.0.2.2")


# --- simultaneous requests -------------------------------------------------------------------

Attempt = Callable[[int], Awaitable[Any]]


async def _all_at_once(attempt: Attempt) -> tuple[int, set[str]]:
    """Ten at the same time: how many got through, and why the others did not."""
    results = await asyncio.gather(*(attempt(i) for i in range(10)), return_exceptions=True)
    refused = [r for r in results if isinstance(r, LimitExceededError)]
    unexpected = [
        r for r in results if isinstance(r, BaseException) and not isinstance(r, LimitExceededError)
    ]
    assert unexpected == []
    return len(results) - len(refused), {r.reason for r in refused}


@pytest.mark.parametrize(
    ("limit", "allowed", "reason"),
    [
        ("demo_tickets_per_visitor_hour", 3, "visitor_limit"),
        ("demo_tickets_per_ip_hour", 3, "ip_limit"),
        ("demo_tickets_per_ip_day", 3, "ip_limit"),
        ("demo_tickets_per_day", 3, "daily_limit"),
        ("demo_runs_per_visitor", 1, "run_in_progress"),
        ("demo_runs_per_ip", 1, "ip_limit"),
        ("demo_runs_total", 2, "demo_busy"),
    ],
)
async def test_simultaneous_tickets_cannot_pass_a_limit(
    sessions: Sessions, limit: str, allowed: int, reason: str
) -> None:
    settings = _settings(**{limit: allowed})
    demo = await _start(sessions, settings)

    passed, reasons = await _all_at_once(lambda i: _ticket(sessions, settings, demo))

    assert (passed, reasons) == (allowed, {reason})


@pytest.mark.parametrize(
    ("limit", "reason"),
    [
        ("demo_starts_per_ip_hour", "ip_limit"),
        ("demo_starts_per_ip_day", "ip_limit"),
        ("demo_active_visitors", "demo_busy"),
    ],
)
async def test_simultaneous_starts_cannot_pass_a_limit(
    sessions: Sessions, limit: str, reason: str
) -> None:
    settings = _settings(**{limit: 3})

    assert await _all_at_once(lambda i: _start(sessions, settings)) == (3, {reason})


# --- slots after a crash ---------------------------------------------------------------------


async def test_a_crashed_run_frees_its_slot_when_it_expires(sessions: Sessions) -> None:
    settings = _settings(demo_runs_total=1, demo_run_slot_seconds=0.2)
    demo = await _start(sessions, settings)
    await _ticket(sessions, settings, demo)  # and nobody ever renews or releases it
    await _refused(_ticket(sessions, settings, demo))

    await asyncio.sleep(0.25)

    await _ticket(sessions, settings, demo)


async def test_a_renewed_slot_stays_taken(sessions: Sessions) -> None:
    settings = _settings(demo_runs_total=1, demo_run_slot_seconds=0.2)
    demo = await _start(sessions, settings)
    ticket_id = await _ticket(sessions, settings, demo)

    async with sessions() as session:
        await limits.renew_slot(session, _settings(demo_run_slot_seconds=60), ticket_id)
        await session.commit()
    await asyncio.sleep(0.25)

    await _refused(_ticket(sessions, settings, demo))
    await _finish(sessions, ticket_id)
    async with sessions() as session:  # renewing never takes back a slot that was given up
        await limits.renew_slot(session, _settings(demo_run_slot_seconds=60), ticket_id)
        await session.commit()
    await _ticket(sessions, settings, demo)
