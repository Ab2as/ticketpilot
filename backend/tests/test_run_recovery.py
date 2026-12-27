"""app/demo/recovery.py: runs that were cut off are marked failed, never run again."""

import asyncio
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.agents.replies import NEEDS_HUMAN_REPLY
from app.core.config import Settings
from app.demo.limits import reserve_ticket
from app.demo.recovery import fail_interrupted_runs
from app.demo.sessions import start_demo
from app.models.demo import DemoUsage
from app.models.support import Action, AgentRun, Ticket
from tests.agents.fakes import FakeLLM, reply_step, review_step, triage_step
from tests.api.conftest import make_runner
from tests.limits import NO_LIMITS

Sessions = async_sessionmaker[AsyncSession]
SETTINGS = Settings(database_url="postgresql+asyncpg://unused/unused", **NO_LIMITS)  # type: ignore[arg-type]


@pytest.fixture
async def sessions(migrated_url: str) -> AsyncIterator[Sessions]:
    engine = create_async_engine(migrated_url)
    yield async_sessionmaker(engine, expire_on_commit=False)
    await engine.dispose()


async def _cut_off(
    sessions: Sessions,
    *,
    slot: timedelta = timedelta(seconds=-1),
    graph_state: dict[str, Any] | None = None,
    with_run: bool = True,
) -> uuid.UUID:
    """A ticket whose agent run stopped without saving. slot: when it expires, from now."""
    ticket_id = uuid.uuid4()
    async with sessions() as session:
        demo = await start_demo(session, old_token=None, ip="192.0.2.1", settings=SETTINGS)
        await reserve_ticket(
            session, SETTINGS, session_id=demo.session_id, ip="192.0.2.1", ticket_id=ticket_id
        )
        usage = (
            await session.scalars(select(DemoUsage).where(DemoUsage.ticket_id == ticket_id))
        ).one()
        usage.slot_expires_at = datetime.now(UTC) + slot
        session.add(
            Ticket(
                id=ticket_id,
                customer_id=demo.customers[0].id,
                subject="s",
                body="b",
                status="in_progress" if with_run else "open",
            )
        )
        await session.flush()
        if with_run:
            run = AgentRun(
                ticket_id=ticket_id,
                graph_state=graph_state or {"outcome": None},
                steps=[],
                tokens_in=0,
                tokens_out=0,
                cost_micro_usd=0,
                latency_ms=0,
            )
            session.add(run)
            await session.flush()
            session.add(
                Action(
                    run_id=run.id,
                    tool="issue_refund",
                    idempotency_key=str(ticket_id),
                    params={"amount_paise": 500},
                    status="executed",
                )
            )
        await session.commit()
    return ticket_id


async def _state(sessions: Sessions, ticket_id: uuid.UUID) -> tuple[str, dict[str, Any], Any]:
    """Ticket status, the graph_state of its only run, and when its slot expires."""
    async with sessions() as session:
        ticket = await session.get_one(Ticket, ticket_id)
        run = (await session.scalars(select(AgentRun).where(AgentRun.ticket_id == ticket_id))).one()
        slot = await session.scalar(
            select(DemoUsage.slot_expires_at).where(DemoUsage.ticket_id == ticket_id)
        )
        return ticket.status, run.graph_state, slot


FAILED = {"outcome": "failed", "reason": "run_interrupted", "draft_reply": NEEDS_HUMAN_REPLY}


@pytest.mark.parametrize("with_run", [True, False])
async def test_a_cut_off_run_is_failed_and_its_ticket_escalated(
    sessions: Sessions, with_run: bool
) -> None:
    # Without a run: the API stopped between saving the ticket and starting the agent.
    ticket_id = await _cut_off(sessions, with_run=with_run)

    assert await fail_interrupted_runs(sessions) == 1

    assert await _state(sessions, ticket_id) == ("escalated", FAILED, None)
    assert await fail_interrupted_runs(sessions) == 0


async def test_an_action_that_already_happened_is_left_as_it_is(sessions: Sessions) -> None:
    ticket_id = await _cut_off(sessions)

    await fail_interrupted_runs(sessions)

    async with sessions() as session:
        actions = await session.scalars(
            select(Action.status).where(Action.idempotency_key == str(ticket_id))
        )
        assert actions.all() == ["executed"]


async def test_a_run_that_still_holds_its_slot_is_left_alone(sessions: Sessions) -> None:
    ticket_id = await _cut_off(sessions, slot=timedelta(minutes=1))

    assert await fail_interrupted_runs(sessions) == 0

    assert (await _state(sessions, ticket_id))[:2] == ("in_progress", {"outcome": None})


async def test_a_run_with_an_outcome_keeps_it(sessions: Sessions) -> None:
    state = {"outcome": "replied", "reason": None, "draft_reply": "Hello."}
    ticket_id = await _cut_off(sessions, graph_state=state)

    assert await fail_interrupted_runs(sessions) == 0

    assert await _state(sessions, ticket_id) == ("in_progress", state, None)


async def test_a_ticket_that_was_cleaned_up_only_loses_its_slot(sessions: Sessions) -> None:
    ticket_id = await _cut_off(sessions, with_run=False)
    async with sessions() as session:
        await session.execute(text("DELETE FROM tickets"))
        await session.commit()

    assert await fail_interrupted_runs(sessions) == 0

    async with sessions() as session:
        slot = select(DemoUsage.slot_expires_at).where(DemoUsage.ticket_id == ticket_id)
        assert await session.scalar(slot) is None


async def test_two_copies_at_once_fail_each_run_once(sessions: Sessions) -> None:
    tickets = [await _cut_off(sessions, with_run=i % 2 == 0) for i in range(6)]

    counts = await asyncio.gather(*(fail_interrupted_runs(sessions) for _ in range(3)))

    assert sum(counts) == 6
    for ticket_id in tickets:
        assert await _state(sessions, ticket_id) == ("escalated", FAILED, None)


async def test_a_run_that_ends_after_it_was_failed_does_not_change_the_result(
    sessions: Sessions,
) -> None:
    """The database was away for a while: the visitor has already been told."""

    class LateLLM(FakeLLM):
        async def complete(self, *args: Any, **kwargs: Any) -> Any:
            if len(self.calls) == 2:
                assert await fail_interrupted_runs(sessions) == 1
            return await super().complete(*args, **kwargs)

    ticket_id = await _cut_off(sessions, with_run=False)
    llm = LateLLM([triage_step(), reply_step("Hello."), review_step()])
    runner = make_runner(sessions, llm)
    runner.bus.open(ticket_id)
    events = runner.bus.subscribe(ticket_id)
    assert events is not None

    await runner.run(ticket_id)

    assert await _state(sessions, ticket_id) == ("escalated", FAILED, None)
    done = [event async for event in events][-1]
    assert {key: done[key] for key in FAILED} == FAILED
    async with sessions() as session:
        run = (await session.scalars(select(AgentRun))).one()
    assert run.tokens_in == 30 and run.steps, "what it did is still on record"
