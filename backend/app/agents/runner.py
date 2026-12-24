"""Runs the resolver for one ticket, streams its steps and saves the run in agent_runs."""

import asyncio
import json
import logging
import time
import traceback
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from datetime import UTC, datetime
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agents.events import RunEventBus
from app.agents.graph import AgentResult, TicketContext, run_resolver
from app.agents.mcp_client import McpConfigError, McpToolClient, ToolClient, ToolUnavailableError
from app.agents.replies import NEEDS_HUMAN_REPLY
from app.core.config import Settings
from app.core.llm import LLMProvider
from app.demo.limits import release_slot, renew_slot
from app.models.enums import TicketStatus
from app.models.support import AgentRun, Ticket

logger = logging.getLogger("ticketpilot.agent")

ToolsFactory = Callable[[], AbstractAsyncContextManager[ToolClient]]


def mcp_tools_factory(settings: Settings) -> ToolsFactory:
    """A fresh MCP session per run. A missing token fails the run (needs human), not startup."""

    def factory() -> AbstractAsyncContextManager[ToolClient]:
        return McpToolClient(
            settings.mcp_url,
            settings.mcp_auth_token,
            timeout_seconds=settings.mcp_tool_timeout_seconds,
        )

    return factory


def _handover(reason: str) -> AgentResult:
    step = {"step": 0, "type": "needs_human", "reason": reason}
    return AgentResult(
        outcome="needs_human",
        draft_reply=NEEDS_HUMAN_REPLY,
        reason=reason,
        steps=[step],
        tokens_in=0,
        tokens_out=0,
        llm_calls=0,
    )


def _log(event: str, ticket_id: uuid.UUID, run_id: uuid.UUID, **fields: Any) -> None:
    """Structured log line: ids, outcome and numbers only, never ticket text or tool data."""
    payload = {"event": event, "ticket_id": str(ticket_id), "run_id": str(run_id), **fields}
    logger.info(json.dumps(payload))


def _log_exception(event: str, ticket_id: uuid.UUID, run_id: uuid.UUID, exc: Exception) -> None:
    """Background task errors: nobody else would see them.

    Logs the exception type and where it was raised, never its message or a traceback:
    those can carry ticket text or DB parameters (draft reply, tool data).
    """
    frames = traceback.extract_tb(exc.__traceback__)
    where = f"{frames[-1].filename}:{frames[-1].lineno}" if frames else None
    payload = {
        "event": event,
        "ticket_id": str(ticket_id),
        "run_id": str(run_id),
        "error": type(exc).__name__,
        "where": where,
    }
    logger.error(json.dumps(payload))


class AgentRunner:
    def __init__(
        self,
        *,
        sessionmaker: async_sessionmaker[AsyncSession],
        llm: LLMProvider,
        tools_factory: ToolsFactory,
        settings: Settings,
        bus: RunEventBus,
    ) -> None:
        self._sessionmaker = sessionmaker
        self._llm = llm
        self._tools_factory = tools_factory
        self._settings = settings
        self.bus = bus

    async def aclose(self) -> None:
        await self._llm.aclose()

    async def run(self, ticket_id: uuid.UUID) -> None:
        """Run the agent on a saved ticket. Never raises: failures end as 'needs human'."""
        run_id = uuid.uuid4()
        started = time.perf_counter()
        _log("agent_run_started", ticket_id, run_id)
        try:
            async with self._slot_kept(ticket_id, run_id):
                try:
                    result = await self._resolve(ticket_id, run_id)
                except Exception as exc:
                    # A bug, not an LLM/tool failure (those are handled in the graph). The run is
                    # still saved and the ticket goes to a human.
                    _log_exception("agent_run_crashed", ticket_id, run_id, exc)
                    result = _handover("internal_error")
            latency_ms = round((time.perf_counter() - started) * 1000)
            try:
                saved = await self._save(ticket_id, run_id, result, latency_ms)
            except Exception as exc:
                _log_exception("agent_run_save_failed", ticket_id, run_id, exc)
                await self.bus.publish(
                    ticket_id, {"type": "done", "run_id": str(run_id), "outcome": "error"}
                )
                return
            await self.bus.publish(
                ticket_id,
                {
                    "type": "done",
                    "run_id": str(run_id),
                    **{key: saved.get(key) for key in ("outcome", "reason", "draft_reply")},
                },
            )
            _log(
                "agent_run_finished",
                ticket_id,
                run_id,
                outcome=saved["outcome"],
                reason=saved["reason"],
                llm_calls=result.llm_calls,
                latency_ms=latency_ms,
            )
        finally:
            await self.bus.close(ticket_id)

    @asynccontextmanager
    async def _slot_kept(self, ticket_id: uuid.UUID, run_id: uuid.UUID) -> AsyncIterator[None]:
        """Renew the run's slot while it is going (app/demo/limits.py).

        Not for longer than twice the time limit, which is far more than the last step may take:
        a run that is stuck all the same must not hold its slot forever.
        """
        settings = self._settings
        until = time.monotonic() + 2 * settings.agent_run_time_limit_seconds

        async def renew() -> None:
            while time.monotonic() < until:
                await asyncio.sleep(settings.demo_run_slot_seconds / 4)
                try:
                    async with self._sessionmaker() as session:
                        await renew_slot(session, settings, ticket_id)
                        await session.commit()
                except Exception as exc:
                    _log_exception("agent_slot_renewal_failed", ticket_id, run_id, exc)

        renewing = asyncio.create_task(renew())
        try:
            yield
        finally:
            renewing.cancel()
            await asyncio.gather(renewing, return_exceptions=True)

    async def _resolve(self, ticket_id: uuid.UUID, run_id: uuid.UUID) -> AgentResult:
        async with self._sessionmaker() as session:
            ticket = await session.get_one(Ticket, ticket_id)
            # customer_id comes from this record and nowhere else.
            context = TicketContext(
                ticket_id=ticket.id,
                customer_id=ticket.customer_id,
                subject=ticket.subject,
                body=ticket.body,
            )
            ticket.status = TicketStatus.IN_PROGRESS
            # Saved before the graph runs: write actions are logged against this row.
            session.add(
                AgentRun(
                    id=run_id,
                    ticket_id=ticket_id,
                    graph_state={"outcome": None},
                    steps=[],
                    tokens_in=0,
                    tokens_out=0,
                    cost_micro_usd=0,
                    latency_ms=0,
                )
            )
            await session.commit()

        async def emit(event: dict[str, Any]) -> None:
            await self.bus.publish(ticket_id, event)

        try:
            async with self._tools_factory() as tools:
                return await run_resolver(
                    context,
                    llm=self._llm,
                    tools=tools,
                    settings=self._settings,
                    emit=emit,
                    run_id=run_id,
                )
        except (McpConfigError, ToolUnavailableError) as exc:
            _log("mcp_unavailable", ticket_id, run_id, error=type(exc).__name__)
            result = _handover("tools_unavailable")
            for step in result.steps:
                await emit(step)
            return result

    async def _save(
        self, ticket_id: uuid.UUID, run_id: uuid.UUID, result: AgentResult, latency_ms: int
    ) -> dict[str, Any]:
        """Returns the saved graph_state.

        A run that was given up in the meantime (app/demo/recovery.py) stays failed: the visitor
        has been told so. Only what it did is added.
        """
        async with self._sessionmaker() as session:
            # With the run, so the slot of a run that could not be saved expires instead.
            await release_slot(session, ticket_id)
            # Usually saved at run start; missing when the run crashed before that.
            run = await session.get(AgentRun, run_id, with_for_update=True)
            if run is None:
                run = AgentRun(id=run_id, ticket_id=ticket_id)
                session.add(run)
            given_up = run.graph_state is not None and run.graph_state.get("outcome") is not None
            state = {
                "outcome": result.outcome,
                "reason": result.reason,
                "draft_reply": result.draft_reply,
                "llm_calls": result.llm_calls,
                "triage": result.triage.model_dump(mode="json") if result.triage else None,
            }
            if given_up:
                state = run.graph_state
            run.graph_state = state
            run.steps = result.steps
            run.tokens_in = result.tokens_in
            run.tokens_out = result.tokens_out
            run.cost_micro_usd = 0  # local Ollama; Bedrock pricing comes with that provider
            run.latency_ms = latency_ms
            if given_up:
                await session.commit()
                return state
            ticket = await session.get_one(Ticket, ticket_id)
            if result.triage is not None:
                # Advisory labels for the queue; never used for authorization.
                ticket.category = result.triage.category.value
                ticket.priority = result.triage.priority.value
            # A draft waits for a person to send it; an action held by the risk gate waits for
            # approval; an executed action resolves the ticket; a handover goes to the human queue.
            ticket.status = {
                "replied": TicketStatus.IN_PROGRESS,
                "awaiting_approval": TicketStatus.AWAITING_APPROVAL,
                "action_executed": TicketStatus.RESOLVED,
            }.get(result.outcome, TicketStatus.ESCALATED)
            if ticket.status == TicketStatus.RESOLVED:
                ticket.resolved_at = datetime.now(UTC)
            await session.commit()
            return state
