"""Ticket endpoints for visitors of the public demo: create a ticket and run the agent, list and
read tickets, and stream the agent's steps as SSE.

Every route needs the visitor's session and reaches only that visitor's data (app/demo/access.py).
What a response shows is listed field by field: never graph_state, prompts, model output, errors
or idempotency keys. The stream is the one place with the agent's thoughts and reply, cleaned by
public_event.

SECURITY: no rate limits or CSRF protection yet. Until then local use only (docker-compose
publishes the API on 127.0.0.1): anyone who can reach it can start a demo, and every ticket costs
LLM calls.
"""

import json
import uuid
from collections.abc import AsyncIterator
from datetime import datetime
from typing import Annotated, Any

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Request, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, StringConstraints
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.approvals import ACTION_TOOLS
from app.agents.events import public_event
from app.agents.runner import AgentRunner
from app.core.config import Settings, get_settings
from app.core.db import get_session
from app.demo.access import VisitorDep, find_ticket, in_scope, lock_own_customer
from app.demo.client_ip import ClientIpDep
from app.demo.limits import reserve_ticket
from app.models.business import Customer
from app.models.enums import ActionStatus, TicketCategory, TicketPriority, TicketStatus
from app.models.support import Action, AgentRun, Ticket

router = APIRouter(prefix="/tickets", tags=["tickets"])

Subject = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]
Body = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=5000)]
SessionDep = Annotated[AsyncSession, Depends(get_session)]
SettingsDep = Annotated[Settings, Depends(get_settings)]


class CreateTicketIn(BaseModel):
    customer_id: uuid.UUID
    subject: Subject
    body: Body


class CreateTicketOut(BaseModel):
    ticket_id: uuid.UUID
    stream_url: str


class TicketSummaryOut(BaseModel):
    ticket_id: uuid.UUID
    customer_id: uuid.UUID
    subject: str
    status: TicketStatus
    category: TicketCategory | None
    priority: TicketPriority | None
    created_at: datetime
    resolved_at: datetime | None


class TicketListOut(BaseModel):
    items: list[TicketSummaryOut]


class TicketActionOut(BaseModel):
    action_id: uuid.UUID
    tool: str
    status: ActionStatus
    amount_paise: int
    risk_score: int | None
    created_at: datetime
    executed_at: datetime | None
    undone_at: datetime | None


class TicketOut(TicketSummaryOut):
    body: str
    # Refunds and reships of the ticket, oldest first.
    actions: list[TicketActionOut]


def get_agent_runner(request: Request) -> AgentRunner:
    runner: AgentRunner = request.app.state.agent_runner
    return runner


RunnerDep = Annotated[AgentRunner, Depends(get_agent_runner)]


@router.post("", status_code=status.HTTP_202_ACCEPTED)
async def create_ticket(
    payload: CreateTicketIn,
    visitor: VisitorDep,
    session: SessionDep,
    runner: RunnerDep,
    settings: SettingsDep,
    ip: ClientIpDep,
    background: BackgroundTasks,
) -> CreateTicketOut:
    """Only for one of the visitor's own demo customers. 429 when a limit is reached."""
    customer_id = await lock_own_customer(session, visitor, payload.customer_id)
    if customer_id is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Customer not found")

    ticket_id = uuid.uuid4()
    await reserve_ticket(
        session, settings, session_id=visitor.session_id, ip=ip, ticket_id=ticket_id
    )
    ticket = Ticket(
        id=ticket_id,
        customer_id=customer_id,
        subject=payload.subject,
        body=payload.body,
        status=TicketStatus.OPEN,
    )
    session.add(ticket)
    await session.commit()

    # Open the stream before the run starts, so an early subscriber misses nothing.
    runner.bus.open(ticket.id)
    # In-process for now; moves to a Celery task when the worker exists.
    background.add_task(runner.run, ticket.id)
    return CreateTicketOut(ticket_id=ticket.id, stream_url=f"/tickets/{ticket.id}/stream")


def _summary(ticket: Ticket) -> TicketSummaryOut:
    return TicketSummaryOut(
        ticket_id=ticket.id,
        customer_id=ticket.customer_id,
        subject=ticket.subject,
        status=TicketStatus(ticket.status),
        category=TicketCategory(ticket.category) if ticket.category else None,
        priority=TicketPriority(ticket.priority) if ticket.priority else None,
        created_at=ticket.created_at,
        resolved_at=ticket.resolved_at,
    )


def _action_out(action: Action) -> TicketActionOut:
    return TicketActionOut(
        action_id=action.id,
        tool=action.tool,
        status=ActionStatus(action.status),
        # The executed amount, which a person may have lowered, before the proposed one.
        amount_paise=(action.undo_payload or action.params)["amount_paise"],
        risk_score=action.risk_score,
        created_at=action.created_at,
        executed_at=action.executed_at,
        undone_at=action.undone_at,
    )


@router.get("")
async def list_tickets(
    visitor: VisitorDep, session: SessionDep, limit: Annotated[int, Query(ge=1, le=100)] = 50
) -> TicketListOut:
    """The visitor's tickets, newest first."""
    tickets = await session.scalars(
        select(Ticket)
        .join(Customer, Ticket.customer_id == Customer.id)
        .where(in_scope(visitor))
        .order_by(Ticket.created_at.desc(), Ticket.id)
        .limit(limit)
    )
    return TicketListOut(items=[_summary(ticket) for ticket in tickets])


@router.get("/{ticket_id}")
async def read_ticket(ticket_id: uuid.UUID, visitor: VisitorDep, session: SessionDep) -> TicketOut:
    ticket = await find_ticket(session, visitor, ticket_id)
    if ticket is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Ticket not found")
    actions = await session.scalars(
        select(Action)
        .join(AgentRun, Action.run_id == AgentRun.id)
        .where(AgentRun.ticket_id == ticket.id, Action.tool.in_(ACTION_TOOLS))
        .order_by(Action.created_at, Action.id)
    )
    return TicketOut(
        **_summary(ticket).model_dump(),
        body=ticket.body,
        actions=[_action_out(action) for action in actions],
    )


def _sse(event: dict[str, Any]) -> str:
    event = public_event(event)
    return f"event: {event.get('type', 'message')}\ndata: {json.dumps(event, default=str)}\n\n"


async def _replay(run: AgentRun) -> AsyncIterator[dict[str, Any]]:
    draft = run.graph_state.get("draft_reply")
    for step in run.steps:
        # An undo replaces the draft; do not replay the old "we have refunded you" reply.
        if step.get("type") == "reply" and step.get("text") != draft:
            continue
        yield step
    # The fields of a live "done" event (runner.py), never the whole graph_state.
    shown = {key: run.graph_state.get(key) for key in ("outcome", "reason", "draft_reply")}
    yield {"type": "done", "run_id": str(run.id), **shown}


@router.get("/{ticket_id}/stream")
async def stream_ticket(
    ticket_id: uuid.UUID, visitor: VisitorDep, session: SessionDep, runner: RunnerDep
) -> StreamingResponse:
    if await find_ticket(session, visitor, ticket_id) is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Ticket not found")

    events = runner.bus.subscribe(ticket_id)
    if events is None:
        # Not running: replay the latest saved run. Saved before its channel closes.
        run = await session.scalar(
            select(AgentRun)
            .where(AgentRun.ticket_id == ticket_id)
            .order_by(AgentRun.created_at.desc())
            .limit(1)
        )
        if run is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "No agent run for this ticket")
        events = _replay(run)
    # A stream lasts as long as the run; it must not keep a database connection that long.
    await session.close()

    async def body() -> AsyncIterator[str]:
        async for event in events:
            yield _sse(event)

    return StreamingResponse(
        body(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
