"""What a visitor who reaches a limit gets, and that nothing else happens. The counting itself is
tested in tests/test_demo_limits.py."""

import asyncio
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from httpx import Response
from sqlalchemy import func, select, text, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agents.events import Event, RunEventBus
from app.agents.runner import AgentRunner
from app.core.llm import ChatMessage, LLMResponse
from app.models.demo import DemoUsage
from tests.agents.fakes import FakeLLM, reply_step, review_step, triage_step
from tests.api.conftest import DemoClient, NewVisitor, make_runner

Sessions = async_sessionmaker[AsyncSession]
GOOD_RUN = [triage_step(), reply_step("Hello."), review_step()]
TABLES = ("tickets", "agent_runs", "demo_sessions", "customers", "orders", "demo_usage")


class GatedLLM(FakeLLM):
    """Waits at its first call until the gate is opened, but not forever if a test is wrong."""

    def __init__(self) -> None:
        super().__init__(list(GOOD_RUN))
        self.started, self.gate = asyncio.Event(), asyncio.Event()

    async def complete(self, messages: list[ChatMessage], **kwargs: Any) -> LLMResponse:
        self.started.set()
        async with asyncio.timeout(5):
            await self.gate.wait()
        return await super().complete(messages, **kwargs)


async def _counts(sessionmaker: Sessions) -> dict[str, int]:
    async with sessionmaker() as session:
        return {
            table: int(await session.scalar(text(f"SELECT count(*) FROM {table}")) or 0)  # noqa: S608
            for table in TABLES
        }


def _assert_refused(response: Response, reason: str) -> None:
    assert response.status_code == 429
    assert int(response.headers["retry-after"]) >= 1
    data = response.json()
    assert set(data) == {"detail", "reason"}
    assert data["reason"] == reason
    assert "try again" in data["detail"] or "wait" in data["detail"] or "tomorrow" in data["detail"]


@pytest.fixture(autouse=True)
async def _no_earlier_usage(sessionmaker: Sessions) -> None:
    """The tests of this module share a database."""
    async with sessionmaker() as session:
        await session.execute(text("DELETE FROM demo_usage"))
        await session.execute(text("UPDATE demo_sessions SET expires_at = now()"))
        await session.commit()


async def _set_slot(sessionmaker: Sessions, expires_at: datetime | None) -> None:
    async with sessionmaker() as session:
        await session.execute(
            update(DemoUsage).where(DemoUsage.kind == "ticket").values(slot_expires_at=expires_at)
        )
        await session.commit()


async def _slot(sessionmaker: Sessions) -> datetime | None:
    async with sessionmaker() as session:
        return (
            await session.scalars(
                select(DemoUsage.slot_expires_at).where(DemoUsage.kind == "ticket")
            )
        ).one()


# --- 429 -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("limit", "running", "reason"),
    [
        ("demo_tickets_per_visitor_hour", False, "visitor_limit"),
        ("demo_tickets_per_ip_hour", False, "ip_limit"),
        ("demo_tickets_per_ip_day", False, "ip_limit"),
        ("demo_tickets_per_day", False, "daily_limit"),
        ("demo_runs_per_visitor", True, "run_in_progress"),
        ("demo_runs_total", True, "demo_busy"),
    ],
)
async def test_a_ticket_over_a_limit_saves_nothing_and_calls_no_llm(
    api: NewVisitor, sessionmaker: Sessions, limit: str, running: bool, reason: str
) -> None:
    llm = FakeLLM(list(GOOD_RUN))
    client = await api(make_runner(sessionmaker, llm), **{limit: 1})
    assert (await client.new_ticket()).status_code == 202
    if running:
        await _set_slot(sessionmaker, datetime.now(UTC) + timedelta(minutes=1))
    before, calls = await _counts(sessionmaker), len(llm.calls)

    refused = await client.new_ticket()

    _assert_refused(refused, reason)
    assert await _counts(sessionmaker) == before
    assert len(llm.calls) == calls


@pytest.mark.parametrize(
    ("limit", "reason"),
    [
        ("demo_starts_per_ip_hour", "ip_limit"),
        ("demo_starts_per_ip_day", "ip_limit"),
        ("demo_active_visitors", "demo_busy"),
    ],
)
async def test_a_start_over_a_limit_saves_nothing_and_sets_no_cookie(
    api: NewVisitor, sessionmaker: Sessions, limit: str, reason: str
) -> None:
    client = await api(**{limit: 1})
    before = await _counts(sessionmaker)
    async with DemoClient() as stranger:
        refused = await stranger.post("/demo/start")

    _assert_refused(refused, reason)
    assert "set-cookie" not in refused.headers
    assert await _counts(sessionmaker) == before
    assert (await client.get("/tickets")).status_code == 200


async def test_simultaneous_tickets_start_one_run(api: NewVisitor, sessionmaker: Sessions) -> None:
    llm = GatedLLM()
    client = await api(make_runner(sessionmaker, llm), demo_runs_per_visitor=1)

    responses: list[Response] = []
    for request in asyncio.as_completed([client.new_ticket() for _ in range(6)]):
        responses.append(await request)
        if len(responses) == 5:  # all but the one whose agent waits at the gate
            llm.gate.set()

    assert sorted(r.status_code for r in responses) == [202] + [429] * 5
    assert len(llm.calls) == len(GOOD_RUN)


async def test_restarting_during_a_run_does_not_give_a_second_one(
    api: NewVisitor, sessionmaker: Sessions
) -> None:
    llm = GatedLLM()
    client = await api(make_runner(sessionmaker, llm), demo_runs_per_visitor=1)
    running = asyncio.create_task(client.new_ticket())
    await llm.started.wait()

    await client.start_demo()
    refused = await client.new_ticket()
    llm.gate.set()

    _assert_refused(refused, "run_in_progress")
    assert (await running).status_code == 202


async def test_dropping_the_cookie_does_not_reset_the_limit_of_the_ip(
    api: NewVisitor, sessionmaker: Sessions
) -> None:
    llm = FakeLLM([*GOOD_RUN, *GOOD_RUN])
    client = await api(make_runner(sessionmaker, llm), demo_tickets_per_ip_hour=1)
    await client.new_ticket()
    client.cookies.clear()
    await client.start_demo()

    _assert_refused(await client.new_ticket(), "ip_limit")


async def test_a_faked_ip_header_does_not_help(api: NewVisitor, sessionmaker: Sessions) -> None:
    llm = FakeLLM([*GOOD_RUN, *GOOD_RUN])
    client = await api(
        make_runner(sessionmaker, llm), demo_tickets_per_ip_hour=1, demo_starts_per_ip_hour=1
    )
    await client.new_ticket()
    client.headers["X-Forwarded-For"] = "198.51.100.77"

    _assert_refused(await client.new_ticket(), "ip_limit")
    _assert_refused(await client.post("/demo/start"), "ip_limit")


async def test_visitors_behind_a_trusted_proxy_are_told_apart(
    api: NewVisitor, sessionmaker: Sessions
) -> None:
    client = await api(demo_starts_per_ip_hour=1, trusted_proxies=["192.0.2.0/24"])

    statuses = []
    for forwarded in ("198.51.100.1", "198.51.100.2", "9.9.9.9, 198.51.100.1"):
        response = await client.post("/demo/start", headers={"X-Forwarded-For": forwarded})
        statuses.append(response.status_code)

    assert statuses == [201, 201, 429]


async def test_someone_elses_customer_is_a_404_and_not_counted(
    api: NewVisitor, sessionmaker: Sessions
) -> None:
    client = await api(demo_tickets_per_visitor_hour=1)
    before = await _counts(sessionmaker)

    for _ in range(2):
        assert (await client.new_ticket(customer_id=str(uuid.uuid4()))).status_code == 404
    assert await _counts(sessionmaker) == before


# --- the slot of a run -----------------------------------------------------------------------


async def test_the_slot_is_free_before_the_visitor_hears_that_the_run_is_done(
    api: NewVisitor, sessionmaker: Sessions
) -> None:
    """Otherwise a page that sends the next ticket at once gets a 429."""
    at_done: list[datetime | None] = []

    class Bus(RunEventBus):
        async def publish(self, ticket_id: uuid.UUID, event: Event) -> None:
            if event["type"] == "done":
                at_done.append(await _slot(sessionmaker))
            await super().publish(ticket_id, event)

    client = await api(make_runner(sessionmaker, FakeLLM(list(GOOD_RUN)), bus=Bus()))
    await client.new_ticket()

    assert at_done == [None]


async def test_a_long_run_keeps_its_slot(api: NewVisitor, sessionmaker: Sessions) -> None:
    llm = GatedLLM()
    runner = make_runner(sessionmaker, llm, demo_run_slot_seconds=0.4)
    client = await api(runner, demo_runs_total=1, demo_run_slot_seconds=0.4)
    running = asyncio.create_task(client.new_ticket())
    await llm.started.wait()
    await asyncio.sleep(1)

    refused = await client.new_ticket()
    llm.gate.set()

    _assert_refused(refused, "demo_busy")
    assert (await running).status_code == 202
    assert await _slot(sessionmaker) is None


async def test_a_stuck_run_cannot_keep_its_slot_forever(
    api: NewVisitor, sessionmaker: Sessions
) -> None:
    llm = GatedLLM()
    limits = {"demo_run_slot_seconds": 0.2, "agent_run_time_limit_seconds": 0.2}
    client = await api(make_runner(sessionmaker, llm, **limits), **limits)
    running = asyncio.create_task(client.new_ticket())
    await llm.started.wait()
    await asyncio.sleep(1)

    expires_at = await _slot(sessionmaker)
    llm.gate.set()
    await running

    assert expires_at is not None and expires_at < datetime.now(UTC)


async def test_a_run_that_was_not_saved_leaves_its_slot_to_expire(
    api: NewVisitor, sessionmaker: Sessions, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The recovery finds it by its slot (app/demo/recovery.py)."""

    async def broken(*args: Any) -> None:
        raise RuntimeError("no database")

    monkeypatch.setattr(AgentRunner, "_save", broken)
    client = await api(make_runner(sessionmaker, FakeLLM(list(GOOD_RUN))))
    await client.new_ticket()

    assert await _slot(sessionmaker) is not None


async def test_a_failing_renewal_does_not_stop_the_run(
    api: NewVisitor, sessionmaker: Sessions, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def broken(*args: Any) -> None:
        raise RuntimeError("no database")

    monkeypatch.setattr("app.agents.runner.renew_slot", broken)
    llm = GatedLLM()
    client = await api(make_runner(sessionmaker, llm, demo_run_slot_seconds=0.1))
    running = asyncio.create_task(client.new_ticket())
    await llm.started.wait()
    await asyncio.sleep(0.2)
    llm.gate.set()

    ticket = (await running).json()["ticket_id"]
    async with sessionmaker() as session:
        outcome = await session.scalar(
            text("SELECT graph_state->>'outcome' FROM agent_runs WHERE ticket_id = :t"),
            {"t": ticket},
        )
        assert await session.scalar(select(func.count(DemoUsage.id))) == 2
    assert outcome == "replied"
