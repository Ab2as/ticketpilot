"""Ticket endpoints: create a ticket and run the agent; stream the agent's steps as SSE.

SECURITY: no authentication or rate limiting yet. Local use only (docker-compose publishes
the API on 127.0.0.1). The exposure today: anyone who can reach the API can POST a ticket
with any customer's email, get its ID back, and stream that run. Random UUIDv4 ticket IDs do
not help against this, because the caller creates the ticket. The stream leaves out raw tool
data (see public_event), but the agent's thoughts and draft reply can still mention the
customer's orders and payments. The 404 for an unknown email also reveals which emails are
customers. Before any public deployment: authenticate callers, create tickets only for the
logged-in customer (never from an email in the body), check the caller owns the ticket on
every read, and rate-limit ticket creation (each one costs LLM calls).
"""

import json
import uuid
from collections.abc import AsyncIterator
from typing import Annotated, Any

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, StringConstraints
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.events import public_event
from app.agents.runner import AgentRunner
from app.core.db import get_session
from app.models.business import Customer
from app.models.enums import TicketStatus
from app.models.support import AgentRun, Ticket

router = APIRouter(prefix="/tickets", tags=["tickets"])

Email = Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=320)]
Subject = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]
Body = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=5000)]
SessionDep = Annotated[AsyncSession, Depends(get_session)]


class CreateTicketIn(BaseModel):
    customer_email: Email
    subject: Subject
    body: Body


class CreateTicketOut(BaseModel):
    ticket_id: uuid.UUID
    stream_url: str


def get_agent_runner(request: Request) -> AgentRunner:
    runner: AgentRunner = request.app.state.agent_runner
    return runner


RunnerDep = Annotated[AgentRunner, Depends(get_agent_runner)]


@router.post("", status_code=status.HTTP_202_ACCEPTED)
async def create_ticket(
    payload: CreateTicketIn,
    session: SessionDep,
    runner: RunnerDep,
    background: BackgroundTasks,
) -> CreateTicketOut:
    customer_id = await session.scalar(
        select(Customer.id).where(Customer.email == payload.customer_email)
    )
    if customer_id is None:
        # The email is not echoed back: it is personal data.
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Customer not found")

    ticket = Ticket(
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
    yield {"type": "done", "run_id": str(run.id), **run.graph_state}


@router.get("/{ticket_id}/stream")
async def stream_ticket(
    ticket_id: uuid.UUID, session: SessionDep, runner: RunnerDep
) -> StreamingResponse:
    if await session.get(Ticket, ticket_id) is None:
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

    async def body() -> AsyncIterator[str]:
        async for event in events:
            yield _sse(event)

    return StreamingResponse(
        body(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
