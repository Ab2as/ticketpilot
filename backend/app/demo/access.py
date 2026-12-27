"""Who may touch which data. The one place that decides it, for tickets and actions alike.

Every query on behalf of a caller is limited by in_scope(). A row outside the scope is simply not
found, so someone else's id gives the same answer as an id that does not exist.
"""

import uuid
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from sqlalchemy import ColumnElement, select, true
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.core.db import get_session
from app.demo.origin import READING_METHODS, check_origin
from app.demo.sessions import SESSION_COOKIE, find_session
from app.models.business import Customer
from app.models.support import Ticket


@dataclass(frozen=True)
class Visitor:
    """Sees the customers of their own demo session, and all that belongs to them."""

    session_id: uuid.UUID


@dataclass(frozen=True)
class Operator:
    """The holder of ADMIN_API_TOKEN, on the server only. Sees everything."""


Scope = Visitor | Operator


def in_scope(scope: Scope) -> ColumnElement[bool]:
    """Condition for a query that joins Customer."""
    if isinstance(scope, Operator):
        return true()
    return Customer.demo_session_id == scope.session_id


async def find_ticket(session: AsyncSession, scope: Scope, ticket_id: uuid.UUID) -> Ticket | None:
    ticket: Ticket | None = await session.scalar(
        select(Ticket)
        .join(Customer, Ticket.customer_id == Customer.id)
        .where(Ticket.id == ticket_id, in_scope(scope))
    )
    return ticket


async def lock_own_customer(
    session: AsyncSession, visitor: Visitor, customer_id: uuid.UUID
) -> uuid.UUID | None:
    """The customer's id if it is the visitor's, kept from being deleted until the commit.

    Waits for a cleanup that is deleting the visitor, and then finds nothing.
    """
    found: uuid.UUID | None = await session.scalar(
        select(Customer.id)
        .where(Customer.id == customer_id, in_scope(visitor))
        .with_for_update(read=True, key_share=True)
    )
    return found


async def current_visitor(
    request: Request,
    session: Annotated[AsyncSession, Depends(get_session)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> Visitor:
    """The caller's session. One answer for a missing, unknown and expired one.

    Every visitor route needs this, so the Origin check cannot be forgotten on a new one.
    """
    if request.method not in READING_METHODS:
        check_origin(request, settings)
    token = request.cookies.get(SESSION_COOKIE)
    session_id = await find_session(session, token) if token else None
    # Gives the connection back: the session itself stays open until the response is sent, and
    # approvals open one of their own. The next query simply takes a connection again.
    await session.close()
    if session_id is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Start the demo first")
    return Visitor(session_id)


VisitorDep = Annotated[Visitor, Depends(current_visitor)]
