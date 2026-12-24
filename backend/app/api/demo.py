"""The public demo: start a private copy of the data, and act as its support admin."""

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request, Response, status
from pydantic import BaseModel, ConfigDict
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.approvals import ActionOutcome
from app.api.admin_actions import ApproveFields, Note, PendingOut, ServiceDep, http_errors
from app.core.config import Settings, get_settings
from app.core.db import get_session
from app.demo.access import VisitorDep
from app.demo.client_ip import ClientIpDep
from app.demo.origin import check_origin
from app.demo.sessions import SESSION_COOKIE, start_demo

# Recorded as the reviewer. Visitors have no names, and must not type someone else's.
VISITOR_REVIEWER = "demo visitor"

router = APIRouter(prefix="/demo", tags=["demo"])


class DemoCustomerOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    key: str
    name: str
    scenario: str


class DemoStartOut(BaseModel):
    customers: list[DemoCustomerOut]


class DemoApproveIn(ApproveFields):
    pass


class DemoRejectIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    note: Note | None = None


@router.post("/start", status_code=status.HTTP_201_CREATED)
async def start(
    request: Request,
    response: Response,
    session: Annotated[AsyncSession, Depends(get_session)],
    settings: Annotated[Settings, Depends(get_settings)],
    ip: ClientIpDep,
) -> DemoStartOut:
    """A new visitor session with its own copy of the demo customers.

    Calling it again gives a fresh copy and ends the session before it. It does not reset any
    limit: 429 when one is reached.
    """
    check_origin(request, settings)
    demo = await start_demo(
        session, old_token=request.cookies.get(SESSION_COOKIE), ip=ip, settings=settings
    )
    response.set_cookie(
        SESSION_COOKIE,
        demo.token,
        max_age=settings.demo_session_hours * 3600,
        httponly=True,
        samesite="lax",
        secure=settings.env != "local",
    )
    return DemoStartOut(customers=[DemoCustomerOut.model_validate(c) for c in demo.customers])


@router.get("/actions/pending")
async def list_pending(
    visitor: VisitorDep, service: ServiceDep, limit: Annotated[int, Query(ge=1, le=100)] = 50
) -> PendingOut:
    """The visitor's own actions that need a person. See /admin/actions/pending."""
    return PendingOut(items=await service.pending(limit, scope=visitor))


@router.post("/actions/{action_id}/approve")
async def approve_action(
    action_id: uuid.UUID, body: DemoApproveIn, visitor: VisitorDep, service: ServiceDep
) -> ActionOutcome:
    with http_errors():
        return await service.approve(
            action_id,
            scope=visitor,
            reviewer=VISITOR_REVIEWER,
            amount_paise=body.amount_paise,
            note=body.note,
        )


@router.post("/actions/{action_id}/reject")
async def reject_action(
    action_id: uuid.UUID, body: DemoRejectIn, visitor: VisitorDep, service: ServiceDep
) -> ActionOutcome:
    with http_errors():
        return await service.reject(
            action_id, scope=visitor, reviewer=VISITOR_REVIEWER, note=body.note
        )


@router.post("/actions/{action_id}/undo")
async def undo_action(
    action_id: uuid.UUID, visitor: VisitorDep, service: ServiceDep
) -> ActionOutcome:
    with http_errors():
        return await service.undo(action_id, scope=visitor, reviewer=VISITOR_REVIEWER)
